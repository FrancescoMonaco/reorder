// Native CUDA 13.x Generic cuSPARSE CSR & BSR SpMM Benchmark (FP32 & FP16 TC)
// Computes C = 1.0 * A * B + 0.0 * C with row-major dense B (K x N) and C (M x N).
// Supports direct MatrixMarket loading + 1-based 1-line/2-line permutation files.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cusparse.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::cerr << "[CUDA_ERR] " << __FILE__ << ":" << __LINE__ << ": "  \
                      << cudaGetErrorString(err__) << std::endl;               \
            return 2;                                                          \
        }                                                                      \
    } while (0)

#define CHECK_CUSPARSE(call)                                                   \
    do {                                                                       \
        cusparseStatus_t st__ = (call);                                        \
        if (st__ != CUSPARSE_STATUS_SUCCESS) {                                 \
            std::cerr << "[CUSPARSE_ERR] " << __FILE__ << ":" << __LINE__      \
                      << ": " << cusparseGetErrorName(st__) << " ("            \
                      << cusparseGetErrorString(st__) << ")" << std::endl;     \
            return 3;                                                          \
        }                                                                      \
    } while (0)

__global__ void float_to_half_kernel(const float* __restrict__ src,
                                     __half* __restrict__ dst,
                                     size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = __float2half(src[i]);
    }
}

__global__ void fill_half_kernel(__half* __restrict__ dst, size_t n, float val) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    __half hv = __float2half(val);
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = hv;
    }
}

__global__ void fill_float_kernel(float* __restrict__ dst, size_t n, float val) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = val;
    }
}

struct CSR {
    int rows = 0;
    int cols = 0;
    int64_t nnz = 0;
    std::vector<int> row_ptr;
    std::vector<int> col_ind;
    std::vector<float> values;
};

static bool load_mtx_csr(const std::string& path, CSR& out) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        std::cerr << "[IO_ERR] Cannot open " << path << "\n";
        return false;
    }
    static std::vector<char> io_buf(1 << 22);
    std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size());

    char line[4096];
    if (!std::fgets(line, sizeof(line), fp)) {
        std::fclose(fp);
        return false;
    }
    std::string header(line);
    std::string hlow = header;
    std::transform(hlow.begin(), hlow.end(), hlow.begin(),
                   [](unsigned char c) { return (char)std::tolower(c); });
    bool is_pattern = (hlow.find("pattern") != std::string::npos);
    bool is_symmetric = (hlow.find("symmetric") != std::string::npos);
    bool is_skew = (hlow.find("skew-symmetric") != std::string::npos);

    while (std::fgets(line, sizeof(line), fp)) {
        if (line[0] == '%' || line[0] == '\n' || line[0] == '\r') continue;
        break;
    }
    int64_t m = 0, n = 0, nnz_in = 0;
    if (std::sscanf(line, "%lld %lld %lld",
                    (long long*)&m, (long long*)&n, (long long*)&nnz_in) != 3) {
        std::fclose(fp);
        std::cerr << "[IO_ERR] Invalid MatrixMarket dimension line\n";
        return false;
    }

    struct Entry {
        int r, c;
        float v;
    };
    std::vector<Entry> coo;
    coo.reserve(is_symmetric ? (size_t)nnz_in * 2 : (size_t)nnz_in);

    for (int64_t i = 0; i < nnz_in; ++i) {
        if (!std::fgets(line, sizeof(line), fp)) break;
        int r = 0, c = 0;
        double val = 1.0;
        if (is_pattern) {
            if (std::sscanf(line, "%d %d", &r, &c) < 2) continue;
        } else {
            int got = std::sscanf(line, "%d %d %lf", &r, &c, &val);
            if (got < 2) continue;
            if (got < 3) val = 1.0;
        }
        --r;
        --c;
        if (r < 0 || r >= m || c < 0 || c >= n) continue;
        // Clamp extreme values for FP16 safety while keeping non-trivial structure
        float fv = (float)val;
        if (!std::isfinite(fv) || fv == 0.0f) fv = 1.0f;
        if (std::fabs(fv) > 10.0f) fv = (fv > 0.0f) ? 1.0f : -1.0f;
        coo.push_back({r, c, fv});
        if (is_symmetric && r != c) {
            coo.push_back({c, r, is_skew ? -fv : fv});
        }
    }
    std::fclose(fp);

    out.rows = (int)m;
    out.cols = (int)n;
    out.row_ptr.assign((size_t)m + 1, 0);
    for (const auto& e : coo) out.row_ptr[(size_t)e.r + 1]++;
    for (int i = 0; i < out.rows; ++i) out.row_ptr[i + 1] += out.row_ptr[i];

    std::vector<int> col_tmp(coo.size());
    std::vector<float> val_tmp(coo.size());
    std::vector<int> cur(out.row_ptr.begin(), out.row_ptr.end() - 1);
    for (const auto& e : coo) {
        int pos = cur[e.r]++;
        col_tmp[pos] = e.c;
        val_tmp[pos] = e.v;
    }

    // Sort and deduplicate each row
    std::vector<int> new_row_ptr((size_t)m + 1, 0);
    std::vector<int> new_col;
    std::vector<float> new_val;
    new_col.reserve(coo.size());
    new_val.reserve(coo.size());
    std::vector<std::pair<int, float>> row_buf;
    for (int r = 0; r < out.rows; ++r) {
        int s = out.row_ptr[r];
        int e = out.row_ptr[r + 1];
        row_buf.clear();
        row_buf.reserve((size_t)(e - s));
        for (int p = s; p < e; ++p) row_buf.emplace_back(col_tmp[p], val_tmp[p]);
        std::sort(row_buf.begin(), row_buf.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        int prev = -1;
        for (const auto& kv : row_buf) {
            if (kv.first == prev) continue;
            prev = kv.first;
            new_col.push_back(kv.first);
            new_val.push_back(kv.second);
        }
        new_row_ptr[r + 1] = (int)new_col.size();
    }

    out.row_ptr = std::move(new_row_ptr);
    out.col_ind = std::move(new_col);
    out.values = std::move(new_val);
    out.nnz = (int64_t)out.col_ind.size();
    return true;
}

static bool load_perm_file(const std::string& path,
                           const std::string& perm_type,
                           int rows,
                           int cols,
                           std::vector<int>& row_perm,
                           std::vector<int>& col_perm) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        std::cerr << "[IO_ERR] Cannot open perm file " << path << "\n";
        return false;
    }
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(ifs, line)) {
        bool non_ws = false;
        for (char ch : line) {
            if (!std::isspace((unsigned char)ch)) {
                non_ws = true;
                break;
            }
        }
        if (non_ws) lines.push_back(line);
    }
    if (lines.empty()) {
        std::cerr << "[IO_ERR] Empty perm file " << path << "\n";
        return false;
    }

    auto parse_line = [](const std::string& s) {
        std::vector<int> v;
        std::istringstream iss(s);
        int x;
        while (iss >> x) v.push_back(x - 1);  // 1-based -> 0-based
        return v;
    };

    auto check_bijection = [](const std::vector<int>& p, int n, const char* kind) -> bool {
        if ((int)p.size() != n) {
            std::cerr << "[PERM_ERR] " << kind << " perm size " << p.size() << " != " << n << "\n";
            return false;
        }
        std::vector<uint8_t> seen((size_t)n, 0);
        for (int v : p) {
            if (v < 0 || v >= n || seen[(size_t)v]) {
                std::cerr << "[PERM_ERR] " << kind << " perm is not a valid bijection (bad value " << v << ")\n";
                return false;
            }
            seen[(size_t)v] = 1;
        }
        return true;
    };

    row_perm = parse_line(lines[0]);
    if (!check_bijection(row_perm, rows, "row")) return false;

    if (perm_type == "SYMMETRIC") {
        if (lines.size() >= 2) {
            col_perm = parse_line(lines[1]);
        } else {
            col_perm = row_perm;
        }
        if (!check_bijection(col_perm, cols, "col")) return false;
    } else if (perm_type == "ASYMMETRIC") {
        if (lines.size() >= 2) {
            col_perm = parse_line(lines[1]);
            if (!check_bijection(col_perm, cols, "col")) return false;
        } else {
            col_perm.clear();  // row-only
        }
    } else {
        col_perm.clear();
    }
    return true;
}

static CSR apply_perm_csr(const CSR& A,
                          const std::vector<int>& row_perm,
                          const std::vector<int>& col_perm) {
    CSR B;
    B.rows = A.rows;
    B.cols = A.cols;
    B.nnz = A.nnz;
    B.row_ptr.assign((size_t)B.rows + 1, 0);
    B.col_ind.resize((size_t)A.nnz);
    B.values.resize((size_t)A.nnz);

    std::vector<int> inv_col;
    if (!col_perm.empty()) {
        inv_col.assign((size_t)A.cols, -1);
        for (int nc = 0; nc < A.cols; ++nc) inv_col[col_perm[nc]] = nc;
    }

    for (int nr = 0; nr < B.rows; ++nr) {
        int orow = row_perm[nr];
        B.row_ptr[nr + 1] = B.row_ptr[nr] + (A.row_ptr[orow + 1] - A.row_ptr[orow]);
    }

    std::vector<std::pair<int, float>> tmp;
    for (int nr = 0; nr < B.rows; ++nr) {
        int orow = row_perm[nr];
        int s = A.row_ptr[orow];
        int e = A.row_ptr[orow + 1];
        int dst = B.row_ptr[nr];
        if (!inv_col.empty()) {
            tmp.clear();
            tmp.reserve((size_t)(e - s));
            for (int p = s; p < e; ++p) {
                tmp.emplace_back(inv_col[A.col_ind[p]], A.values[p]);
            }
            std::sort(tmp.begin(), tmp.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < tmp.size(); ++i) {
                B.col_ind[dst + (int)i] = tmp[i].first;
                B.values[dst + (int)i] = tmp[i].second;
            }
        } else {
            for (int p = s; p < e; ++p) {
                B.col_ind[dst + (p - s)] = A.col_ind[p];
                B.values[dst + (p - s)] = A.values[p];
            }
        }
    }
    return B;
}

static double median_of(std::vector<float> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n % 2 == 1) return (double)v[n / 2];
    return 0.5 * ((double)v[n / 2 - 1] + (double)v[n / 2]);
}

static int run_csr_generic(cusparseHandle_t handle,
                           const CSR& A,
                           int* d_row_ptr,
                           int* d_col_ind,
                           float* d_csr_val,
                           bool use_fp16,
                           int n_cols,
                           int warmup,
                           int iters) {
    void *d_B = nullptr, *d_C = nullptr;
    __half* d_csr_val_fp16 = nullptr;
    size_t size_B = (size_t)A.cols * (size_t)n_cols;
    size_t size_C = (size_t)A.rows * (size_t)n_cols;
    cudaDataType dtype = use_fp16 ? CUDA_R_16F : CUDA_R_32F;

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    float convert_ms = 0.0f;

    if (use_fp16) {
        CHECK_CUDA(cudaMalloc(&d_csr_val_fp16, (size_t)A.nnz * sizeof(__half)));
        CHECK_CUDA(cudaEventRecord(ev0));
        int grid = (int)std::min<size_t>(((size_t)A.nnz + 255) / 256, 65535);
        if (grid > 0) float_to_half_kernel<<<grid, 256>>>(d_csr_val, d_csr_val_fp16, (size_t)A.nnz);
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        CHECK_CUDA(cudaEventElapsedTime(&convert_ms, ev0, ev1));

        CHECK_CUDA(cudaMalloc(&d_B, size_B * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_C, size_C * sizeof(__half)));
        fill_half_kernel<<<256, 256>>>((__half*)d_B, size_B, 0.25f);
        CHECK_CUDA(cudaMemset(d_C, 0, size_C * sizeof(__half)));
    } else {
        CHECK_CUDA(cudaMalloc(&d_B, size_B * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_C, size_C * sizeof(float)));
        fill_float_kernel<<<256, 256>>>((float*)d_B, size_B, 0.25f);
        CHECK_CUDA(cudaMemset(d_C, 0, size_C * sizeof(float)));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    void* d_vals = use_fp16 ? (void*)d_csr_val_fp16 : (void*)d_csr_val;
    cusparseSpMatDescr_t matA;
    cusparseDnMatDescr_t matB, matC;
    CHECK_CUSPARSE(cusparseCreateCsr(&matA, A.rows, A.cols, A.nnz,
                                     d_row_ptr, d_col_ind, d_vals,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                     CUSPARSE_INDEX_BASE_ZERO, dtype));
    CHECK_CUSPARSE(cusparseCreateDnMat(&matB, A.cols, n_cols, n_cols, d_B,
                                       dtype, CUSPARSE_ORDER_ROW));
    CHECK_CUSPARSE(cusparseCreateDnMat(&matC, A.rows, n_cols, n_cols, d_C,
                                       dtype, CUSPARSE_ORDER_ROW));

    float alpha = 1.0f, beta = 0.0f;
    size_t buf_size = 0;
    CHECK_CUSPARSE(cusparseSpMM_bufferSize(
        handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, matB, &beta, matC, CUDA_R_32F,
        CUSPARSE_SPMM_CSR_ALG2, &buf_size));

    void* d_buf = nullptr;
    if (buf_size > 0) CHECK_CUDA(cudaMalloc(&d_buf, buf_size));

    CHECK_CUDA(cudaEventRecord(ev0));
    CHECK_CUSPARSE(cusparseSpMM_preprocess(
        handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, matB, &beta, matC, CUDA_R_32F,
        CUSPARSE_SPMM_CSR_ALG2, d_buf));
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float prep_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&prep_ms, ev0, ev1));
    convert_ms += prep_ms;

    for (int i = 0; i < warmup; ++i) {
        CHECK_CUSPARSE(cusparseSpMM(
            handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, matB, &beta, matC, CUDA_R_32F,
            CUSPARSE_SPMM_CSR_ALG2, d_buf));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> times(iters);
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaEventRecord(ev0));
        CHECK_CUSPARSE(cusparseSpMM(
            handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, matB, &beta, matC, CUDA_R_32F,
            CUSPARSE_SPMM_CSR_ALG2, d_buf));
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        CHECK_CUDA(cudaEventElapsedTime(&times[i], ev0, ev1));
    }

    double med_ms = median_of(times);
    double mean_ms = std::accumulate(times.begin(), times.end(), 0.0) / (double)iters;
    double gflops = (med_ms > 0.0) ? (2.0 * (double)A.nnz * (double)n_cols) / (med_ms * 1e6) : 0.0;
    double val_bytes = use_fp16 ? 2.0 : 4.0;
    double csr_mem_mb = ((double)(A.rows + 1) * 4.0 + (double)A.nnz * (4.0 + val_bytes)) / (1024.0 * 1024.0);

    std::cout << std::fixed << std::setprecision(6)
              << "RESULT kernel=" << (use_fp16 ? "cusparse_csr_fp16" : "cusparse_csr_fp32")
              << " block_size=1"
              << " n_cols=" << n_cols
              << " convert_ms=" << convert_ms
              << " spmm_median_ms=" << med_ms
              << " spmm_mean_ms=" << mean_ms
              << " gflops=" << gflops
              << " nnzb=" << A.nnz
              << " block_density=1.000000"
              << " fill_in=1.000000"
              << " format_mem_mb=" << csr_mem_mb
              << std::endl;

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    if (d_buf) CHECK_CUDA(cudaFree(d_buf));
    CHECK_CUSPARSE(cusparseDestroySpMat(matA));
    CHECK_CUSPARSE(cusparseDestroyDnMat(matB));
    CHECK_CUSPARSE(cusparseDestroyDnMat(matC));
    if (d_csr_val_fp16) CHECK_CUDA(cudaFree(d_csr_val_fp16));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));
    return 0;
}

static int run_bsr_generic(cusparseHandle_t handle,
                           const CSR& A,
                           int* d_row_ptr,
                           int* d_col_ind,
                           float* d_csr_val,
                           int block_dim,
                           bool use_fp16,
                           int n_cols,
                           int warmup,
                           int iters) {
    int mb = (A.rows + block_dim - 1) / block_dim;
    int nb = (A.cols + block_dim - 1) / block_dim;
    int64_t padded_m = (int64_t)mb * (int64_t)block_dim;
    int64_t padded_n = (int64_t)nb * (int64_t)block_dim;

    cusparseMatDescr_t descrA = nullptr, descrC = nullptr;
    CHECK_CUSPARSE(cusparseCreateMatDescr(&descrA));
    CHECK_CUSPARSE(cusparseSetMatType(descrA, CUSPARSE_MATRIX_TYPE_GENERAL));
    CHECK_CUSPARSE(cusparseSetMatIndexBase(descrA, CUSPARSE_INDEX_BASE_ZERO));
    CHECK_CUSPARSE(cusparseCreateMatDescr(&descrC));
    CHECK_CUSPARSE(cusparseSetMatType(descrC, CUSPARSE_MATRIX_TYPE_GENERAL));
    CHECK_CUSPARSE(cusparseSetMatIndexBase(descrC, CUSPARSE_INDEX_BASE_ZERO));

    int* d_bsr_row_ptr = nullptr;
    CHECK_CUDA(cudaMalloc(&d_bsr_row_ptr, (size_t)(mb + 1) * sizeof(int)));

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    // Time CSR -> BSR conversion on GPU
    CHECK_CUDA(cudaEventRecord(ev0));
    int nnzb = 0;
    #pragma GCC diagnostic push
    #pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    CHECK_CUSPARSE(cusparseXcsr2bsrNnz(
        handle, CUSPARSE_DIRECTION_ROW, A.rows, A.cols,
        descrA, d_row_ptr, d_col_ind, block_dim,
        descrC, d_bsr_row_ptr, &nnzb));

    size_t bsr_val_count = (size_t)nnzb * (size_t)block_dim * (size_t)block_dim;
    size_t bsr_fp32_bytes = bsr_val_count * sizeof(float);
    double slots_chk = (double)nnzb * (double)block_dim * (double)block_dim;
    double dens_chk = (slots_chk > 0.0) ? ((double)A.nnz / slots_chk) : 0.0;
    double fill_chk = (A.nnz > 0) ? (slots_chk / (double)A.nnz) : 0.0;
    double val_bytes_chk = use_fp16 ? 2.0 : 4.0;
    double mem_chk = ((double)(mb + 1) * 4.0 + (double)nnzb * 4.0 + slots_chk * val_bytes_chk) / (1024.0 * 1024.0);

    size_t free_mem = 0, total_mem = 0;
    cudaMemGetInfo(&free_mem, &total_mem);
    bool int32_ovf = (nnzb < 0) || (bsr_val_count > 2147483647ULL);
    bool mem_oom = (bsr_fp32_bytes + (size_t)nnzb * sizeof(int) > (size_t)(0.80 * (double)free_mem));
    if (int32_ovf || mem_oom) {
        std::string kname = std::string("cusparse_bsr") + std::to_string(block_dim) +
                            (use_fp16 ? "_fp16" : "_fp32");
        std::cout << std::fixed << std::setprecision(6)
                  << "RESULT kernel=" << kname
                  << " block_size=" << block_dim
                  << " n_cols=" << n_cols
                  << " status=" << (mem_oom ? "OOM" : "BSR_OVF")
                  << " nnzb=" << nnzb
                  << " block_density=" << dens_chk
                  << " fill_in=" << fill_chk
                  << " format_mem_mb=" << mem_chk
                  << std::endl;
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cusparseDestroyMatDescr(descrA);
        cusparseDestroyMatDescr(descrC);
        cudaFree(d_bsr_row_ptr);
        return 0;
    }
    float* d_bsr_val_fp32 = nullptr;
    int* d_bsr_col_ind = nullptr;
    CHECK_CUDA(cudaMalloc(&d_bsr_val_fp32, bsr_fp32_bytes));
    CHECK_CUDA(cudaMalloc(&d_bsr_col_ind, (size_t)nnzb * sizeof(int)));

    CHECK_CUSPARSE(cusparseScsr2bsr(
        handle, CUSPARSE_DIRECTION_ROW, A.rows, A.cols,
        descrA, d_csr_val, d_row_ptr, d_col_ind, block_dim,
        descrC, d_bsr_val_fp32, d_bsr_row_ptr, d_bsr_col_ind));
    #pragma GCC diagnostic pop

    __half* d_bsr_val_fp16 = nullptr;
    if (use_fp16) {
        CHECK_CUDA(cudaMalloc(&d_bsr_val_fp16, bsr_val_count * sizeof(__half)));
        int grid = (int)std::min<size_t>((bsr_val_count + 255) / 256, 65535);
        if (grid > 0) float_to_half_kernel<<<grid, 256>>>(d_bsr_val_fp32, d_bsr_val_fp16, bsr_val_count);
        CHECK_CUDA(cudaFree(d_bsr_val_fp32));
        d_bsr_val_fp32 = nullptr;
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float convert_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&convert_ms, ev0, ev1));

    // Allocate dense B and C (padded to multiples of block_dim)
    size_t size_B = (size_t)padded_n * (size_t)n_cols;
    size_t size_C = (size_t)padded_m * (size_t)n_cols;
    void* d_B = nullptr;
    void* d_C = nullptr;
    cudaDataType dtype = use_fp16 ? CUDA_R_16F : CUDA_R_32F;
    if (use_fp16) {
        CHECK_CUDA(cudaMalloc(&d_B, size_B * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_C, size_C * sizeof(__half)));
        fill_half_kernel<<<256, 256>>>((__half*)d_B, size_B, 0.25f);
        CHECK_CUDA(cudaMemset(d_C, 0, size_C * sizeof(__half)));
    } else {
        CHECK_CUDA(cudaMalloc(&d_B, size_B * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_C, size_C * sizeof(float)));
        fill_float_kernel<<<256, 256>>>((float*)d_B, size_B, 0.25f);
        CHECK_CUDA(cudaMemset(d_C, 0, size_C * sizeof(float)));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    void* d_bsr_vals = use_fp16 ? (void*)d_bsr_val_fp16 : (void*)d_bsr_val_fp32;
    cusparseSpMatDescr_t matA;
    cusparseDnMatDescr_t matB, matC;
    CHECK_CUSPARSE(cusparseCreateBsr(
        &matA, mb, nb, nnzb, block_dim, block_dim,
        d_bsr_row_ptr, d_bsr_col_ind, d_bsr_vals,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO, dtype, CUSPARSE_ORDER_ROW));
    CHECK_CUSPARSE(cusparseCreateDnMat(&matB, padded_n, n_cols, n_cols, d_B,
                                       dtype, CUSPARSE_ORDER_ROW));
    CHECK_CUSPARSE(cusparseCreateDnMat(&matC, padded_m, n_cols, n_cols, d_C,
                                       dtype, CUSPARSE_ORDER_ROW));

    float alpha = 1.0f, beta = 0.0f;
    size_t buf_size = 0;
    CHECK_CUSPARSE(cusparseSpMM_bufferSize(
        handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, matB, &beta, matC, CUDA_R_32F,
        CUSPARSE_SPMM_BSR_ALG1, &buf_size));

    void* d_buf = nullptr;
    if (buf_size > 0) CHECK_CUDA(cudaMalloc(&d_buf, buf_size));

    CHECK_CUDA(cudaEventRecord(ev0));
    CHECK_CUSPARSE(cusparseSpMM_preprocess(
        handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
        &alpha, matA, matB, &beta, matC, CUDA_R_32F,
        CUSPARSE_SPMM_BSR_ALG1, d_buf));
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float prep2_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&prep2_ms, ev0, ev1));
    convert_ms += prep2_ms;

    for (int i = 0; i < warmup; ++i) {
        CHECK_CUSPARSE(cusparseSpMM(
            handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, matB, &beta, matC, CUDA_R_32F,
            CUSPARSE_SPMM_BSR_ALG1, d_buf));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> times(iters);
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaEventRecord(ev0));
        CHECK_CUSPARSE(cusparseSpMM(
            handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
            &alpha, matA, matB, &beta, matC, CUDA_R_32F,
            CUSPARSE_SPMM_BSR_ALG1, d_buf));
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        CHECK_CUDA(cudaEventElapsedTime(&times[i], ev0, ev1));
    }

    double med_ms = median_of(times);
    double mean_ms = std::accumulate(times.begin(), times.end(), 0.0) / (double)iters;
    double gflops = (med_ms > 0.0) ? (2.0 * (double)A.nnz * (double)n_cols) / (med_ms * 1e6) : 0.0;
    double slots = (double)nnzb * (double)block_dim * (double)block_dim;
    double density = (slots > 0.0) ? ((double)A.nnz / slots) : 0.0;
    double fill_in = (A.nnz > 0) ? (slots / (double)A.nnz) : 0.0;
    double val_bytes = use_fp16 ? 2.0 : 4.0;
    double bsr_mem_mb = ((double)(mb + 1) * 4.0 + (double)nnzb * 4.0 + slots * val_bytes) / (1024.0 * 1024.0);

    std::string kname = std::string("cusparse_bsr") + std::to_string(block_dim) +
                        (use_fp16 ? "_fp16" : "_fp32");
    std::cout << std::fixed << std::setprecision(6)
              << "RESULT kernel=" << kname
              << " block_size=" << block_dim
              << " n_cols=" << n_cols
              << " convert_ms=" << convert_ms
              << " spmm_median_ms=" << med_ms
              << " spmm_mean_ms=" << mean_ms
              << " gflops=" << gflops
              << " nnzb=" << nnzb
              << " block_density=" << density
              << " fill_in=" << fill_in
              << " format_mem_mb=" << bsr_mem_mb
              << std::endl;

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    if (d_buf) CHECK_CUDA(cudaFree(d_buf));
    CHECK_CUSPARSE(cusparseDestroySpMat(matA));
    CHECK_CUSPARSE(cusparseDestroyDnMat(matB));
    CHECK_CUSPARSE(cusparseDestroyDnMat(matC));
    CHECK_CUSPARSE(cusparseDestroyMatDescr(descrA));
    CHECK_CUSPARSE(cusparseDestroyMatDescr(descrC));
    CHECK_CUDA(cudaFree(d_bsr_row_ptr));
    CHECK_CUDA(cudaFree(d_bsr_col_ind));
    if (d_bsr_val_fp32) CHECK_CUDA(cudaFree(d_bsr_val_fp32));
    if (d_bsr_val_fp16) CHECK_CUDA(cudaFree(d_bsr_val_fp16));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0]
                  << " <matrix.mtx> [--perm <file>] [--perm-type ROW|SYMMETRIC|ASYMMETRIC]"
                  << " [--mode csr_fp32|bsr_fp32|bsr_fp16|all] [--blocksize 8]"
                  << " [--n-cols 256] [--warmup 5] [--iters 20]\n";
        return 1;
    }

    std::string mtx_path = argv[1];
    std::string perm_path;
    std::string perm_type = "SYMMETRIC";
    std::string mode = "all";
    int block_dim = 8;
    int n_cols = 256;
    int warmup = 5;
    int iters = 20;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--perm" && i + 1 < argc) perm_path = argv[++i];
        else if (a == "--perm-type" && i + 1 < argc) perm_type = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--blocksize" && i + 1 < argc) block_dim = std::atoi(argv[++i]);
        else if (a == "--n-cols" && i + 1 < argc) n_cols = std::atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    CSR A;
    if (!load_mtx_csr(mtx_path, A)) return 1;
    if (!perm_path.empty()) {
        std::vector<int> rperm, cperm;
        if (!load_perm_file(perm_path, perm_type, A.rows, A.cols, rperm, cperm)) return 1;
        A = apply_perm_csr(A, rperm, cperm);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "INFO rows=" << A.rows << " cols=" << A.cols
              << " nnz=" << A.nnz << " load_ms=" << load_ms << std::endl;

    // Warm up CUDA context & cuSPARSE handle BEFORE timing anything
    CHECK_CUDA(cudaFree(0));
    cusparseHandle_t handle = nullptr;
    CHECK_CUSPARSE(cusparseCreate(&handle));

    int *d_row_ptr = nullptr, *d_col_ind = nullptr;
    float* d_csr_val = nullptr;
    CHECK_CUDA(cudaMalloc(&d_row_ptr, (size_t)(A.rows + 1) * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_col_ind, (size_t)A.nnz * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_csr_val, (size_t)A.nnz * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_row_ptr, A.row_ptr.data(),
                          (size_t)(A.rows + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_col_ind, A.col_ind.data(),
                          (size_t)A.nnz * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_csr_val, A.values.data(),
                          (size_t)A.nnz * sizeof(float), cudaMemcpyHostToDevice));

    int rc = 0;
    if (mode == "csr_fp32") {
        rc = run_csr_generic(handle, A, d_row_ptr, d_col_ind, d_csr_val, false, n_cols, warmup, iters);
    } else if (mode == "csr_fp16") {
        rc = run_csr_generic(handle, A, d_row_ptr, d_col_ind, d_csr_val, true, n_cols, warmup, iters);
    } else if (mode == "bsr_fp32") {
        rc = run_bsr_generic(handle, A, d_row_ptr, d_col_ind, d_csr_val, block_dim, false, n_cols, warmup, iters);
    } else if (mode == "bsr_fp16") {
        rc = run_bsr_generic(handle, A, d_row_ptr, d_col_ind, d_csr_val, block_dim, true, n_cols, warmup, iters);
    } else if (mode == "all") {
        // Run each kernel independently so one OOM/unsupported BSR size does not block the others
        run_csr_generic(handle, A, d_row_ptr, d_col_ind, d_csr_val, false, n_cols, warmup, iters);
        run_csr_generic(handle, A, d_row_ptr, d_col_ind, d_csr_val, true, n_cols, warmup, iters);
        run_bsr_generic(handle, A, d_row_ptr, d_col_ind, d_csr_val, 8, false, n_cols, warmup, iters);
        run_bsr_generic(handle, A, d_row_ptr, d_col_ind, d_csr_val, 8, true, n_cols, warmup, iters);
        run_bsr_generic(handle, A, d_row_ptr, d_col_ind, d_csr_val, 16, false, n_cols, warmup, iters);
        run_bsr_generic(handle, A, d_row_ptr, d_col_ind, d_csr_val, 16, true, n_cols, warmup, iters);
        rc = 0;
    } else {
        std::cerr << "[ARG_ERR] Unknown mode: " << mode << "\n";
        rc = 1;
    }

    CHECK_CUDA(cudaFree(d_row_ptr));
    CHECK_CUDA(cudaFree(d_col_ind));
    CHECK_CUDA(cudaFree(d_csr_val));
    CHECK_CUSPARSE(cusparseDestroy(handle));
    return rc;
}
