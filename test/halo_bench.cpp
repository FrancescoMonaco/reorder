/**
 * halo_bench — Standalone C++ Scalability Benchmark, Pre-Scrambler, and
 * Fast Permutation Evaluator for Extreme-k & Strong-Scaling Experiments.
 *
 * Three operating modes:
 *   1) HALO Benchmark (default):
 *        ./halo_bench <matrix.mtx> --mode block|part [options]
 *      Loads the matrix once (outside timers), optionally applies deterministic
 *      scramble, runs HALO-Block or HALO-Part with pinned OpenMP threads, writes
 *      1-based .perm (and optional --output-col-perm), and prints standardized
 *      <Timer>[...] and <Metric>[...] lines.
 *
 *   2) Pre-Scrambler (--dump-scrambled <out.mtx>):
 *        ./halo_bench <matrix.mtx> --dump-scrambled <out.mtx> [--scramble-seed S]
 *      Expands MatrixMarket symmetric/hermitian/skew banners, deduplicates,
 *      applies deterministic Fisher-Yates scramble (P A P^T if square symmetric,
 *      else P A Q^T), and writes a clean pattern-general .mtx so HALO,
 *      Mt-KaHyPar, and PaToH operate on the exact same scrambled matrix.
 *
 *   3) Fast Permutation Evaluator (--eval-perm <row.perm>):
 *        ./halo_bench <matrix.mtx> --eval-perm <row.perm> [--eval-col-perm <col.perm>]
 *                     [--b 8] [--eval-k K]
 *      Validates bijection, applies P A P^T (square) or P A Q^T (rectangular),
 *      and computes exact ntiles_bxb, ntiles_bx1, B_min(T_C), B_utopian, Psi,
 *      delta_hw, delta_max, edge_cut_ratio, km1_cut, and row/nnz imbalance in
 *      OpenMP C++.
 */

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <omp.h>
#include <random>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <vector>

#include "club/halo.hpp"
#include "club/matrices.hpp"

namespace {

using Clock = std::chrono::steady_clock;
double now_sec() {
    return std::chrono::duration<double>( Clock::now().time_since_epoch() ).count();
}

double peak_rss_mb() {
    struct rusage ru{};
    if ( getrusage( RUSAGE_SELF, &ru ) != 0 )
        return 0.0;
    return static_cast<double>( ru.ru_maxrss ) / 1024.0;
}

std::string to_lower( std::string s ) {
    for ( char& c : s )
        c = static_cast<char>( std::tolower( static_cast<unsigned char>( c ) ) );
    return s;
}

std::string get_flag( int argc, char* argv[], const std::string& flag ) {
    for ( int i = 1; i < argc; ++i ) {
        std::string arg = argv[i];
        if ( arg.rfind( flag + "=", 0 ) == 0 )
            return arg.substr( flag.size() + 1 );
        if ( arg == flag && i + 1 < argc )
            return argv[i + 1];
    }
    return "";
}

bool has_flag( int argc, char* argv[], const std::string& flag ) {
    for ( int i = 1; i < argc; ++i ) {
        if ( std::string( argv[i] ) == flag )
            return true;
    }
    return false;
}

// Fast FILE*-based MatrixMarket coordinate reader with symmetric mirroring +
// sorted deduplication matching club::CSR::read_from_mtx and scipy.io.mmread.
club::CSR<float, int> read_mtx_fast( const std::string& path ) {
    FILE* fp = std::fopen( path.c_str(), "rb" );
    if ( !fp ) {
        std::cerr << "[halo_bench] Error: cannot open " << path << "\n";
        std::exit( 1 );
    }
    static std::vector<char> io_buf( 1 << 20 );
    std::setvbuf( fp, io_buf.data(), _IOFBF, io_buf.size() );

    char line_buf[4096];
    bool is_symmetric = false;
    bool have_dims = false;
    long m = 0, n = 0, nnz_file = 0;

    if ( std::fgets( line_buf, sizeof( line_buf ), fp ) ) {
        std::string banner( line_buf );
        if ( banner.rfind( "%%MatrixMarket", 0 ) == 0 ) {
            std::istringstream bs( banner );
            std::string tok;
            std::vector<std::string> toks;
            while ( bs >> tok )
                toks.push_back( to_lower( tok ) );
            if ( toks.size() >= 4 ) {
                const std::string& sym = toks.back();
                if ( sym == "symmetric" || sym == "hermitian" || sym == "skew-symmetric" )
                    is_symmetric = true;
            }
        } else {
            std::rewind( fp );
        }
    } else {
        std::cerr << "[halo_bench] Error: empty file " << path << "\n";
        std::fclose( fp );
        std::exit( 1 );
    }

    while ( std::fgets( line_buf, sizeof( line_buf ), fp ) ) {
        char* p = line_buf;
        while ( *p == ' ' || *p == '\t' )
            ++p;
        if ( *p == '\0' || *p == '\n' || *p == '\r' || *p == '%' || *p == '#' )
            continue;
        if ( std::sscanf( p, "%ld %ld %ld", &m, &n, &nnz_file ) == 3 ) {
            have_dims = true;
            break;
        }
    }

    if ( !have_dims || m <= 0 || n <= 0 ) {
        std::cerr << "[halo_bench] Error: failed to read dims from " << path << "\n";
        std::fclose( fp );
        std::exit( 1 );
    }

    const size_t est = is_symmetric ? static_cast<size_t>( nnz_file ) * 2
                                    : static_cast<size_t>( nnz_file );
    std::vector<uint64_t> row_col_keys;
    row_col_keys.reserve( est );

    while ( std::fgets( line_buf, sizeof( line_buf ), fp ) ) {
        char* p = line_buf;
        while ( *p == ' ' || *p == '\t' )
            ++p;
        if ( *p == '\0' || *p == '\n' || *p == '\r' || *p == '%' || *p == '#' )
            continue;
        char* end1 = nullptr;
        long r_raw = std::strtol( p, &end1, 10 );
        if ( end1 == p )
            continue;
        char* end2 = nullptr;
        long c_raw = std::strtol( end1, &end2, 10 );
        if ( end2 == end1 )
            continue;
        long r = r_raw - 1;
        long c = c_raw - 1;
        if ( r < 0 || r >= m || c < 0 || c >= n )
            continue;

        row_col_keys.push_back(
            ( static_cast<uint64_t>( r ) << 32 ) | static_cast<uint32_t>( c ) );
        if ( is_symmetric && r != c && c < m && r < n ) {
            row_col_keys.push_back(
                ( static_cast<uint64_t>( c ) << 32 ) | static_cast<uint32_t>( r ) );
        }
    }
    std::fclose( fp );

    std::sort( row_col_keys.begin(), row_col_keys.end() );
    row_col_keys.erase( std::unique( row_col_keys.begin(), row_col_keys.end() ),
                        row_col_keys.end() );

    club::CSR<float, int> A;
    A.rows = static_cast<int>( m );
    A.cols = static_cast<int>( n );
    A.pattern_only = true;
    A.row_ptr.assign( static_cast<size_t>( m ) + 1, 0 );
    A.nzcount.assign( static_cast<size_t>( m ), 0 );
    A.col_ind.resize( row_col_keys.size() );

    for ( size_t idx = 0; idx < row_col_keys.size(); ++idx ) {
        uint32_t r = static_cast<uint32_t>( row_col_keys[idx] >> 32 );
        uint32_t c = static_cast<uint32_t>( row_col_keys[idx] & 0xffffffffULL );
        A.row_ptr[r + 1]++;
        A.nzcount[r]++;
        A.col_ind[idx] = static_cast<int>( c );
    }
    for ( long r = 0; r < m; ++r )
        A.row_ptr[r + 1] += A.row_ptr[r];

    return A;
}

bool write_mtx_pattern( const std::string& path, const club::CSR<float, int>& A ) {
    FILE* fp = std::fopen( path.c_str(), "wb" );
    if ( !fp ) {
        std::cerr << "[halo_bench] Error: cannot open output mtx " << path << "\n";
        return false;
    }
    static std::vector<char> out_buf( 1 << 20 );
    std::setvbuf( fp, out_buf.data(), _IOFBF, out_buf.size() );
    std::fprintf( fp, "%%%%MatrixMarket matrix coordinate pattern general\n" );
    std::fprintf( fp, "%d %d %zu\n", A.rows, A.cols, A.col_ind.size() );
    for ( int r = 0; r < A.rows; ++r ) {
        for ( int k = A.row_ptr[r]; k < A.row_ptr[r + 1]; ++k ) {
            std::fprintf( fp, "%d %d\n", r + 1, A.col_ind[k] + 1 );
        }
    }
    std::fclose( fp );
    return true;
}

bool save_perm( const std::string& path, const std::vector<size_t>& perm ) {
    FILE* fp = std::fopen( path.c_str(), "wb" );
    if ( !fp ) {
        std::cerr << "[halo_bench] Error: cannot open perm file " << path << "\n";
        return false;
    }
    static std::vector<char> out_buf( 1 << 20 );
    std::setvbuf( fp, out_buf.data(), _IOFBF, out_buf.size() );
    for ( size_t i = 0; i < perm.size(); ++i ) {
        if ( i > 0 )
            std::fputc( ' ', fp );
        std::fprintf( fp, "%zu", perm[i] + 1 );
    }
    std::fputc( '\n', fp );
    std::fclose( fp );
    return true;
}

std::vector<size_t> load_perm( const std::string& path, size_t expected_n ) {
    FILE* fp = std::fopen( path.c_str(), "rb" );
    if ( !fp ) {
        std::cerr << "[halo_bench] Error: cannot open perm file " << path << "\n";
        std::exit( 1 );
    }
    static std::vector<char> in_buf( 1 << 20 );
    std::setvbuf( fp, in_buf.data(), _IOFBF, in_buf.size() );

    std::vector<size_t> perm;
    perm.reserve( expected_n );
    long val = 0;
    while ( std::fscanf( fp, "%ld", &val ) == 1 ) {
        perm.push_back( static_cast<size_t>( val ) );
    }
    std::fclose( fp );

    if ( perm.size() != expected_n ) {
        std::cerr << "[halo_bench] Error: perm length " << perm.size()
                  << " != expected " << expected_n << " in " << path << "\n";
        std::exit( 1 );
    }

    // Detect 1-based vs 0-based
    size_t mn = *std::min_element( perm.begin(), perm.end() );
    size_t mx = *std::max_element( perm.begin(), perm.end() );
    if ( mn == 1 && mx == expected_n ) {
        for ( size_t& x : perm )
            x -= 1;
    } else if ( !( mn == 0 && mx + 1 == expected_n ) ) {
        std::cerr << "[halo_bench] Error: invalid perm range [" << mn << ", " << mx
                  << "] for N=" << expected_n << "\n";
        std::exit( 1 );
    }

    // Validate bijection
    std::vector<uint8_t> seen( expected_n, 0 );
    for ( size_t x : perm ) {
        if ( x >= expected_n || seen[x] ) {
            std::cerr << "[halo_bench] Error: perm is not a valid bijection in " << path << "\n";
            std::exit( 1 );
        }
        seen[x] = 1;
    }
    return perm;
}

void deterministic_scramble( club::CSR<float, int>& A, uint64_t seed ) {
    const size_t N = static_cast<size_t>( A.rows );
    const size_t M = static_cast<size_t>( A.cols );
    const bool sym = ( N == M ) && club::halo::detail::is_structurally_symmetric_exact( A );

    std::mt19937_64 rng( seed );
    std::vector<size_t> rp( N );
    std::iota( rp.begin(), rp.end(), 0 );
    std::shuffle( rp.begin(), rp.end(), rng );

    if ( sym ) {
        club::halo::apply_row_perm( A, rp );
        club::halo::apply_col_perm( A, rp );
    } else {
        std::vector<size_t> cp( M );
        std::iota( cp.begin(), cp.end(), 0 );
        std::shuffle( cp.begin(), cp.end(), rng );
        club::halo::apply_row_perm( A, rp );
        club::halo::apply_col_perm( A, cp );
    }
}

struct EvalMetrics {
    size_t ntiles_bxb = 0;
    size_t ntiles_bx1 = 0;
    size_t min_tile_blocks = 0;
    size_t utopian_blocks = 0;
    size_t nonempty_cols = 0;
    double psi = 0.0;
    double delta_hw = 0.0;
    double delta_max = 0.0;
    double delta_bx1 = 0.0;
    // Partitioning metrics at eval_k
    size_t eval_k = 0;
    size_t km1_cut = 0;
    size_t net_cut = 0;
    double edge_cut_ratio = 0.0;
    double imbalance_rows = 0.0;
    double imbalance_nnz = 0.0;
};

// Evaluates exact block and k-way partition metrics directly on an ALREADY-PERMUTED CSR A.
EvalMetrics evaluate_csr( const club::CSR<float, int>& A, size_t b, size_t eval_k ) {
    EvalMetrics m;
    const size_t N = static_cast<size_t>( A.rows );
    const size_t M = static_cast<size_t>( A.cols );
    const size_t nnz = A.col_ind.size();
    if ( N == 0 || M == 0 || nnz == 0 )
        return m;

    const size_t n_row_stripes = ( N + b - 1 ) / b;
    const size_t n_col_tiles = ( M + b - 1 ) / b;

    // 1) Exact ntiles_bxb and ntiles_bx1 (OpenMP across row stripes)
    size_t total_bxb = 0;
    size_t total_bx1 = 0;

#pragma omp parallel reduction( + : total_bxb, total_bx1 )
    {
        std::vector<uint32_t> stamp_tile( n_col_tiles, 0 );
        std::vector<uint32_t> stamp_col( M, 0 );
        uint32_t cur = 0;

#pragma omp for schedule( dynamic, 64 )
        for ( size_t sr = 0; sr < n_row_stripes; ++sr ) {
            if ( ++cur == 0 ) {
                std::fill( stamp_tile.begin(), stamp_tile.end(), 0 );
                std::fill( stamp_col.begin(), stamp_col.end(), 0 );
                cur = 1;
            }
            const size_t r0 = sr * b;
            const size_t r1 = std::min( N, r0 + b );
            for ( size_t r = r0; r < r1; ++r ) {
                for ( int k = A.row_ptr[r]; k < A.row_ptr[r + 1]; ++k ) {
                    const size_t c = static_cast<size_t>( A.col_ind[k] );
                    if ( stamp_col[c] != cur ) {
                        stamp_col[c] = cur;
                        total_bx1++;
                    }
                    const size_t ct = c / b;
                    if ( stamp_tile[ct] != cur ) {
                        stamp_tile[ct] = cur;
                        total_bxb++;
                    }
                }
            }
        }
    }

    // 2) Exact B_min(T_C) = sum_{t} ceil(|e_t| / b) where |e_t| is number of rows touching col-tile t
    std::vector<uint32_t> tile_row_deg( n_col_tiles, 0 );
    std::vector<uint32_t> col_deg( M, 0 );
    {
        std::vector<uint32_t> seen_tile( n_col_tiles, 0 );
        uint32_t cur = 0;
        for ( size_t r = 0; r < N; ++r ) {
            if ( ++cur == 0 ) {
                std::fill( seen_tile.begin(), seen_tile.end(), 0 );
                cur = 1;
            }
            for ( int k = A.row_ptr[r]; k < A.row_ptr[r + 1]; ++k ) {
                const size_t c = static_cast<size_t>( A.col_ind[k] );
                col_deg[c]++;
                const size_t ct = c / b;
                if ( seen_tile[ct] != cur ) {
                    seen_tile[ct] = cur;
                    tile_row_deg[ct]++;
                }
            }
        }
    }
    size_t bmin = 0;
    for ( size_t t = 0; t < n_col_tiles; ++t )
        bmin += ( tile_row_deg[t] + b - 1 ) / b;
    size_t ne_cols = 0;
    for ( size_t c = 0; c < M; ++c )
        if ( col_deg[c] > 0 )
            ne_cols++;

    m.ntiles_bxb = total_bxb;
    m.ntiles_bx1 = total_bx1;
    m.min_tile_blocks = bmin;
    m.utopian_blocks = ( nnz + b * b - 1 ) / ( b * b );
    m.nonempty_cols = ne_cols;
    m.psi = ( bmin > 0 ) ? static_cast<double>( total_bxb ) / static_cast<double>( bmin ) : 1.0;
    m.delta_hw = ( total_bxb > 0 )
                     ? static_cast<double>( nnz ) / static_cast<double>( total_bxb * b * b )
                     : 0.0;
    m.delta_max = ( bmin > 0 )
                      ? static_cast<double>( nnz ) / static_cast<double>( bmin * b * b )
                      : 0.0;
    m.delta_bx1 = ( total_bx1 > 0 )
                      ? static_cast<double>( nnz ) / static_cast<double>( total_bx1 * b )
                      : 0.0;

    // 3) Partitioning metrics at eval_k (uniform contiguous row slices p(r) = floor(r * k / N))
    if ( eval_k >= 2 ) {
        const size_t K = std::min( eval_k, N );
        m.eval_k = K;

        auto part_of = [N, K]( size_t r ) noexcept -> size_t {
            return ( r * K ) / N;
        };

        std::vector<size_t> part_rows( K, 0 );
        std::vector<size_t> part_nnz( K, 0 );
        for ( size_t r = 0; r < N; ++r ) {
            const size_t p = part_of( r );
            part_rows[p]++;
            part_nnz[p] += static_cast<size_t>( A.row_ptr[r + 1] - A.row_ptr[r] );
        }
        const size_t max_pr = *std::max_element( part_rows.begin(), part_rows.end() );
        const size_t max_pn = *std::max_element( part_nnz.begin(), part_nnz.end() );
        const double avg_pr = static_cast<double>( N ) / static_cast<double>( K );
        const double avg_pn = static_cast<double>( nnz ) / static_cast<double>( K );
        m.imbalance_rows = ( avg_pr > 0.0 ) ? ( static_cast<double>( max_pr ) / avg_pr - 1.0 ) : 0.0;
        m.imbalance_nnz = ( avg_pn > 0.0 ) ? ( static_cast<double>( max_pn ) / avg_pn - 1.0 ) : 0.0;

        // Exact edge cut ratio (square matrices: off-diagonal A[r, c] with part(r) != part(c))
        if ( N == M ) {
            size_t off_diag = 0;
            size_t cut_edges = 0;
#pragma omp parallel for reduction( + : off_diag, cut_edges ) schedule( static )
            for ( size_t r = 0; r < N; ++r ) {
                const size_t pr = part_of( r );
                for ( int k = A.row_ptr[r]; k < A.row_ptr[r + 1]; ++k ) {
                    const size_t c = static_cast<size_t>( A.col_ind[k] );
                    if ( c == r )
                        continue;
                    off_diag++;
                    if ( part_of( c ) != pr )
                        cut_edges++;
                }
            }
            m.edge_cut_ratio = ( off_diag > 0 )
                                   ? static_cast<double>( cut_edges ) / static_cast<double>( off_diag )
                                   : 0.0;
        }

        // Exact column-net KM1 = sum_{c: |c|>0} (lambda(c) - 1) and net_cut = |{c: lambda(c) > 1}|
        // Compute in O(nnz) by scanning parts 0..K-1 in parallel or single-pass stamping per part.
        // Wait: if K is large (e.g. N/8 = 1M), stamping an M-sized array K times is O(K*M) — TOO SLOW!
        // Instead, compute lambda(c) in O(nnz) using last_part[c] since rows r=0..N-1 are visited
        // in NON-DECREASING order of part_of(r)!
        std::vector<int32_t> last_part( M, -1 );
        std::vector<uint32_t> col_lambda( M, 0 );
        for ( size_t r = 0; r < N; ++r ) {
            const int32_t pr = static_cast<int32_t>( part_of( r ) );
            for ( int k = A.row_ptr[r]; k < A.row_ptr[r + 1]; ++k ) {
                const size_t c = static_cast<size_t>( A.col_ind[k] );
                if ( last_part[c] != pr ) {
                    last_part[c] = pr;
                    col_lambda[c]++;
                }
            }
        }
        size_t km1 = 0;
        size_t ncut = 0;
        for ( size_t c = 0; c < M; ++c ) {
            if ( col_lambda[c] > 1 ) {
                km1 += ( col_lambda[c] - 1 );
                ncut++;
            }
        }
        m.km1_cut = km1;
        m.net_cut = ncut;
    }

    return m;
}

void print_eval_metrics( const EvalMetrics& m ) {
    std::printf( "<Metric>[ntiles_bxb] %zu\n", m.ntiles_bxb );
    std::printf( "<Metric>[ntiles_bx1] %zu\n", m.ntiles_bx1 );
    std::printf( "<Metric>[min_tile_blocks] %zu\n", m.min_tile_blocks );
    std::printf( "<Metric>[utopian_blocks] %zu\n", m.utopian_blocks );
    std::printf( "<Metric>[nonempty_cols] %zu\n", m.nonempty_cols );
    std::printf( "<Metric>[psi] %.6f\n", m.psi );
    std::printf( "<Metric>[delta_hw] %.6f\n", m.delta_hw );
    std::printf( "<Metric>[delta_max] %.6f\n", m.delta_max );
    std::printf( "<Metric>[delta_bx1] %.6f\n", m.delta_bx1 );
    if ( m.eval_k >= 2 ) {
        std::printf( "<Metric>[eval_k] %zu\n", m.eval_k );
        std::printf( "<Metric>[km1_cut] %zu\n", m.km1_cut );
        std::printf( "<Metric>[net_cut] %zu\n", m.net_cut );
        std::printf( "<Metric>[edge_cut_ratio] %.6f\n", m.edge_cut_ratio );
        std::printf( "<Metric>[imbalance_rows] %.6f\n", m.imbalance_rows );
        std::printf( "<Metric>[imbalance_nnz] %.6f\n", m.imbalance_nnz );
    }
}

double median_val( std::vector<double> v ) {
    if ( v.empty() )
        return 0.0;
    std::sort( v.begin(), v.end() );
    const size_t mid = v.size() / 2;
    if ( v.size() % 2 == 1 )
        return v[mid];
    return 0.5 * ( v[mid - 1] + v[mid] );
}

} // namespace


int main( int argc, char* argv[] ) {
    if ( argc < 2 || has_flag( argc, argv, "--help" ) || has_flag( argc, argv, "-h" ) ) {
        std::cerr << "Usage: " << argv[0] << " <matrix.mtx> [options]\n"
                  << "Modes:\n"
                  << "  --dump-scrambled <out.mtx>   Expand, scramble deterministically, write pattern .mtx\n"
                  << "  --eval-perm <row.perm>       Evaluate an existing 1-based permutation file\n"
                  << "  --mode block|part            Run HALO-Block (default) or HALO-Part\n"
                  << "Common options:\n"
                  << "  --output-perm <path>         Save 1-based row permutation\n"
                  << "  --output-col-perm <path>     Save 1-based col permutation\n"
                  << "  --eval-col-perm <path>       Optional col permutation for --eval-perm\n"
                  << "  --b <int>                    Block size H=W (default: 8)\n"
                  << "  --K <int>                    Bottom-K sketch size (default: 8)\n"
                  << "  --hub-frac <float>           Hub cutoff fraction (default: 0.005)\n"
                  << "  --precompress-tiles <0|1>    Stage-2 column refinement (default: 1)\n"
                  << "  --nparts <int>               Target k for HALO-Part (sets part_levels = round(log2(k)))\n"
                  << "  --part-levels <int>          Explicit dyadic levels L (k = 2^L)\n"
                  << "  --part-eps <float>           HALO-Part imbalance epsilon (default: 0.05)\n"
                  << "  --fm-passes <int>            HALO-Part FM passes (default: 5)\n"
                  << "  --max-bal-penalty <int>      HALO-Part Phase-B max cut loss (default: 6)\n"
                  << "  --eval-k <int>               Evaluate k-way cut/KM1/imbalance at this k\n"
                  << "  --threads <int>              Pin OpenMP thread count (0 = default)\n"
                  << "  --reps <int>                 Repetitions for median timing (default: 1)\n"
                  << "  --scramble                   Deterministically scramble in-memory before HALO\n"
                  << "  --scramble-seed <uint64>     Scramble RNG seed (default: 42)\n";
        return 1;
    }

    const std::string mtx_path = argv[1];
    const int threads = !get_flag( argc, argv, "--threads" ).empty()
                            ? std::stoi( get_flag( argc, argv, "--threads" ) )
                            : 0;
    if ( threads > 0 )
        omp_set_num_threads( threads );

    const size_t b = !get_flag( argc, argv, "--b" ).empty()
                         ? static_cast<size_t>( std::stoul( get_flag( argc, argv, "--b" ) ) )
                         : 8;
    const uint64_t scramble_seed =
        !get_flag( argc, argv, "--scramble-seed" ).empty()
            ? std::stoull( get_flag( argc, argv, "--scramble-seed" ) )
            : 42ULL;

    double t_load0 = now_sec();
    club::CSR<float, int> A = read_mtx_fast( mtx_path );
    double load_ms = ( now_sec() - t_load0 ) * 1000.0;

    // ---- Mode 1: Pre-Scramble dump ----
    const std::string dump_path = get_flag( argc, argv, "--dump-scrambled" );
    if ( !dump_path.empty() ) {
        deterministic_scramble( A, scramble_seed );
        bool ok = write_mtx_pattern( dump_path, A );
        std::printf( "<Timer>[loading] %.6f ms\n", load_ms );
        std::printf( "<Metric>[rows] %d\n", A.rows );
        std::printf( "<Metric>[cols] %d\n", A.cols );
        std::printf( "<Metric>[nnz] %zu\n", A.col_ind.size() );
        std::printf( "<Metric>[peak_rss_mb] %.3f\n", peak_rss_mb() );
        return ok ? 0 : 1;
    }

    // ---- Mode 2: Fast Permutation Evaluator ----
    const std::string eval_perm_path = get_flag( argc, argv, "--eval-perm" );
    if ( !eval_perm_path.empty() ) {
        size_t eval_k = 0;
        if ( const std::string s = get_flag( argc, argv, "--eval-k" ); !s.empty() )
            eval_k = static_cast<size_t>( std::stoul( s ) );

        std::vector<size_t> rp = load_perm( eval_perm_path, static_cast<size_t>( A.rows ) );
        const std::string eval_cperm_path = get_flag( argc, argv, "--eval-col-perm" );

        club::halo::apply_row_perm( A, rp );
        if ( !eval_cperm_path.empty() ) {
            std::vector<size_t> cp = load_perm( eval_cperm_path, static_cast<size_t>( A.cols ) );
            club::halo::apply_col_perm( A, cp );
        } else if ( A.rows == A.cols ) {
            club::halo::apply_col_perm( A, rp );
        }

        EvalMetrics em = evaluate_csr( A, b, eval_k );
        std::printf( "<Timer>[loading] %.6f ms\n", load_ms );
        std::printf( "<Metric>[rows] %d\n", A.rows );
        std::printf( "<Metric>[cols] %d\n", A.cols );
        std::printf( "<Metric>[nnz] %zu\n", A.col_ind.size() );
        print_eval_metrics( em );
        std::printf( "<Metric>[peak_rss_mb] %.3f\n", peak_rss_mb() );
        return 0;
    }

    // ---- Mode 3: HALO Benchmark ----
    if ( has_flag( argc, argv, "--scramble" ) )
        deterministic_scramble( A, scramble_seed );

    const std::string mode_str = to_lower( get_flag( argc, argv, "--mode" ) );
    const bool part_mode = ( mode_str == "part" || mode_str == "partition" );

    club::halo::Params params;
    params.b = b;
    if ( const std::string s = get_flag( argc, argv, "--K" ); !s.empty() )
        params.K = static_cast<size_t>( std::stoul( s ) );
    if ( const std::string s = get_flag( argc, argv, "--hub-frac" ); !s.empty() )
        params.hub_frac = std::stod( s );
    if ( const std::string s = get_flag( argc, argv, "--precompress-tiles" ); !s.empty() )
        params.precompress_tiles = ( std::stoi( s ) != 0 );

    params.partition_mode = part_mode;
    size_t eval_k = 0;
    if ( part_mode ) {
        if ( const std::string s = get_flag( argc, argv, "--part-levels" ); !s.empty() ) {
            params.part_levels = static_cast<size_t>( std::stoul( s ) );
            eval_k = ( params.part_levels < 60 ) ? ( size_t{ 1 } << params.part_levels ) : 0;
        } else if ( const std::string s = get_flag( argc, argv, "--nparts" ); !s.empty() ) {
            size_t k = static_cast<size_t>( std::stoul( s ) );
            eval_k = k;
            size_t lv = 0;
            size_t p2 = 1;
            while ( p2 < k && lv < 30 ) {
                p2 <<= 1;
                lv++;
            }
            params.part_levels = std::max<size_t>( 1, lv );
        } else {
            eval_k = size_t{ 1 } << params.part_levels;
        }
        if ( const std::string s = get_flag( argc, argv, "--part-eps" ); !s.empty() )
            params.part_eps = std::stod( s );
        if ( const std::string s = get_flag( argc, argv, "--fm-passes" ); !s.empty() )
            params.fm_passes = static_cast<size_t>( std::stoul( s ) );
        if ( const std::string s = get_flag( argc, argv, "--max-bal-penalty" ); !s.empty() )
            params.max_bal_penalty = static_cast<int32_t>( std::stoi( s ) );
    }
    if ( const std::string s = get_flag( argc, argv, "--eval-k" ); !s.empty() )
        eval_k = static_cast<size_t>( std::stoul( s ) );

    const int reps = !get_flag( argc, argv, "--reps" ).empty()
                         ? std::max( 1, std::stoi( get_flag( argc, argv, "--reps" ) ) )
                         : 1;

    std::vector<double> t_endtoend, t_sketch, t_wave, t_pack;
    std::vector<size_t> final_rperm, final_cperm;
    club::CSR<float, int> A_reordered;

    for ( int rep = 0; rep < reps; ++rep ) {
        club::CSR<float, int> work = ( reps == 1 ) ? std::move( A ) : A;
        std::vector<size_t> rp, cp;
        club::halo::Stats st;
        club::halo::reorder( work, params, &rp, &cp, &st );
        t_endtoend.push_back( st.endtoend_ms );
        t_sketch.push_back( st.sketch_ms );
        t_wave.push_back( st.wave_ms );
        t_pack.push_back( st.pack_ms );
        if ( rep + 1 == reps ) {
            final_rperm = std::move( rp );
            final_cperm = std::move( cp );
            A_reordered = std::move( work );
        }
    }

    const double rss_mb = peak_rss_mb();

    const std::string out_perm = get_flag( argc, argv, "--output-perm" );
    bool ok = true;
    if ( !out_perm.empty() )
        ok = save_perm( out_perm, final_rperm );
    const std::string out_cperm = get_flag( argc, argv, "--output-col-perm" );
    if ( ok && !out_cperm.empty() )
        ok = save_perm( out_cperm, final_cperm );

    EvalMetrics em = evaluate_csr( A_reordered, b, eval_k );

    std::printf( "<Timer>[loading] %.6f ms\n", load_ms );
    std::printf( "<Timer>[sketch] %.6f ms\n", median_val( t_sketch ) );
    std::printf( "<Timer>[wave] %.6f ms\n", median_val( t_wave ) );
    std::printf( "<Timer>[pack] %.6f ms\n", median_val( t_pack ) );
    std::printf( "<Timer>[reordering] %.6f ms\n", median_val( t_endtoend ) );
    std::printf( "<Timer>[total_inmem] %.6f ms\n", median_val( t_endtoend ) );
    std::printf( "<Metric>[rows] %d\n", A_reordered.rows );
    std::printf( "<Metric>[cols] %d\n", A_reordered.cols );
    std::printf( "<Metric>[nnz] %zu\n", A_reordered.col_ind.size() );
    std::printf( "<Metric>[threads] %d\n", omp_get_max_threads() );
    print_eval_metrics( em );
    std::printf( "<Metric>[peak_rss_mb] %.3f\n", rss_mb );

    return ok ? 0 : 1;
}
