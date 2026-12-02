#include <chrono>
#include <cstdint>
#include <fstream>
#include <memory>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "club/halo.hpp"
#include "club/reorder.hpp"

namespace nb = nanobind;
using namespace nb::literals;

// ---------------------------------------------------------------------------
// reorder2_from_mtx(path, W, max_iters) -> list[size_t]
// ---------------------------------------------------------------------------
static std::vector<size_t>
reorder2_from_mtx( const std::string& mtx_path, size_t W, size_t max_iters ) {
    std::ifstream infile( mtx_path );
    if ( !infile.is_open() ) {
        throw std::runtime_error( "Failed to open file: " + mtx_path );
    }

    club::CSR<float, int> A;
    A.read_from_mtx( infile );
    infile.close();

    if ( A.rows == 0 ) {
        throw std::runtime_error( "Matrix has zero rows or failed to parse: " + mtx_path );
    }

    std::vector<size_t> perm;
    club::reorder2( A, W, max_iters, &perm );
    return perm;
}

static std::vector<size_t> mask_multilevel_from_mtx( const std::string& mtx_path,
                                                     const std::vector<size_t>& Ws ) {
    std::ifstream infile( mtx_path );
    if ( !infile.is_open() ) {
        throw std::runtime_error( "Failed to open file: " + mtx_path );
    }

    club::CSR<float, int> A;
    std::vector<size_t> perm;
    A.read_from_mtx( infile );
    infile.close();

    if ( A.rows == 0 ) {
        throw std::runtime_error( "Matrix has zero rows or failed to parse: " + mtx_path );
    }

    club::mask_multilevel( A, Ws, perm );
    return perm;
}

// ---------------------------------------------------------------------------
// hybrid_from_mtx(path, W, W_block, lookahead_C, hub_frac) -> list[size_t]
// ---------------------------------------------------------------------------
static std::vector<size_t> hybrid_from_mtx( const std::string& mtx_path,
                                            size_t W,
                                            size_t W_block,
                                            size_t lookahead_C,
                                            double hub_frac ) {
    std::ifstream infile( mtx_path );
    if ( !infile.is_open() ) {
        throw std::runtime_error( "Failed to open file: " + mtx_path );
    }

    club::CSR<float, int> A;
    A.read_from_mtx( infile );
    infile.close();

    if ( A.rows == 0 ) {
        throw std::runtime_error( "Matrix has zero rows or failed to parse: " + mtx_path );
    }

    std::vector<size_t> perm;
    club::reorder_hybrid( A, W, W_block, lookahead_C, hub_frac, &perm );
    return perm;
}

// ---------------------------------------------------------------------------
// halo_from_mtx(...) -> dict
//
// Unified HALO binding supporting Algorithm 1 (HALO-Block, partition_mode=false)
// and Algorithm 2 (HALO-Part, partition_mode=true), plus all ablation knobs in
// club::halo::Params. Routes through club::halo::reorder() so square unsymmetric
// matrices are verified by exact structural symmetry (unless symmetric=true).
// ---------------------------------------------------------------------------
static nb::dict halo_from_mtx( const std::string& mtx_path,
                               size_t b = 8,
                               size_t K = 8,
                               size_t W = 16,
                               double lambda_guard = 0.5,
                               double hub_frac = 0.005,
                               const std::string& sketch_type = "BottomKFractional",
                               const std::string& pack_mode = "BottomKBestFit",
                               size_t M_open = 16,
                               double open_theta = 0.15,
                               bool score_by_jaccard = true,
                               bool precompress_tiles = true,
                               bool partition_mode = false,
                               size_t part_levels = 6,
                               size_t fm_passes = 5,
                               double part_eps = 0.05,
                               int32_t max_bal_penalty = 6,
                               bool strict_nnz_balance = false,
                               bool symmetric = false,
                               uint64_t seed = 0x243f6a8885a308d3ULL ) {
    std::ifstream infile( mtx_path );
    if ( !infile.is_open() ) {
        throw std::runtime_error( "Failed to open file: " + mtx_path );
    }

    club::CSR<float, int> A;
    A.read_from_mtx( infile );
    infile.close();

    if ( A.rows == 0 ) {
        throw std::runtime_error( "Matrix has zero rows or failed to parse: " + mtx_path );
    }

    const size_t n_rows = static_cast<size_t>( A.rows );
    const size_t n_cols = static_cast<size_t>( A.cols );
    const size_t nnz = A.col_ind.size();

    club::halo::Params p;
    p.b = b;
    p.K = K;
    p.W = W;
    p.lambda = lambda_guard;
    p.hub_frac = hub_frac;
    p.sketch_type = club::halo::parse_sketch_type( sketch_type );
    p.pack_mode = club::halo::parse_pack_mode( pack_mode );
    p.M_open = M_open;
    p.open_theta = open_theta;
    p.score_by_jaccard = score_by_jaccard;
    p.precompress_tiles = precompress_tiles;
    p.partition_mode = partition_mode;
    p.part_levels = part_levels;
    p.fm_passes = fm_passes;
    p.part_eps = part_eps;
    p.max_bal_penalty = max_bal_penalty;
    p.strict_nnz_balance = strict_nnz_balance;
    p.symmetric = symmetric;
    p.seed = seed;

    std::vector<size_t> rp, cp;
    club::halo::Stats st;
    club::halo::reorder( A, p, &rp, &cp, &st );

    nb::dict out;
    out["row_perm"] = rp;
    out["col_perm"] = cp;
    out["rows"] = n_rows;
    out["cols"] = n_cols;
    out["nnz"] = nnz;
    out["tau_row"] = st.tau_row;
    out["tau_col"] = st.tau_col;
    out["n_hub_rows"] = st.n_hub_rows;
    out["n_hub_cols"] = st.n_hub_cols;
    out["n_core_rows"] = st.n_core_rows;
    out["n_core_cols"] = st.n_core_cols;
    out["ntiles"] = st.ntiles;
    out["min_tile_blocks"] = st.min_tile_blocks;
    out["utopian_blocks"] = st.utopian_blocks;
    out["psi"] = st.psi;
    out["delta_hw"] = st.delta_hw;
    out["delta_max"] = st.delta_max;
    out["sketch_ms"] = st.sketch_ms;
    out["wave_ms"] = st.wave_ms;
    out["pack_ms"] = st.pack_ms;
    out["endtoend_ms"] = st.endtoend_ms;
    out["sketch_type"] = std::string( club::halo::sketch_type_name( p.sketch_type ) );
    out["pack_mode"] = std::string( club::halo::pack_mode_name( p.pack_mode ) );
    return out;
}

// ---------------------------------------------------------------------------
// halo_partition_from_mtx: HALO-Part (Algorithm 2, partition_mode forced true).
// ---------------------------------------------------------------------------
static nb::dict halo_partition_from_mtx( const std::string& mtx_path,
                                         size_t b = 8,
                                         size_t K = 8,
                                         size_t W = 16,
                                         double lambda_guard = 0.5,
                                         double hub_frac = 0.005,
                                         size_t part_levels = 6,
                                         size_t fm_passes = 5,
                                         double part_eps = 0.05,
                                         int32_t max_bal_penalty = 6,
                                         bool strict_nnz_balance = false,
                                         const std::string& sketch_type = "BottomKFractional",
                                         bool symmetric = false,
                                         uint64_t seed = 0x243f6a8885a308d3ULL ) {
    return halo_from_mtx( mtx_path,
                          b,
                          K,
                          W,
                          lambda_guard,
                          hub_frac,
                          sketch_type,
                          "BottomKBestFit",
                          16,
                          0.15,
                          true,
                          true,
                          true,
                          part_levels,
                          fm_passes,
                          part_eps,
                          max_bal_penalty,
                          strict_nnz_balance,
                          symmetric,
                          seed );
}

// ---------------------------------------------------------------------------
// Python module definition
// ---------------------------------------------------------------------------
NB_MODULE( _reorder_impl, m ) {

    m.doc() = "CLUB and HALO reordering bindings for the Reordering-for-blocks pipeline";

    nb::enum_<club::halo::SketchType>( m, "SketchType" )
        .value( "None_", club::halo::SketchType::None )
        .value( "Sketch128Legacy", club::halo::SketchType::Sketch128Legacy )
        .value( "BottomKUnweighted", club::halo::SketchType::BottomKUnweighted )
        .value( "BottomKFractional", club::halo::SketchType::BottomKFractional );

    nb::enum_<club::halo::PackMode>( m, "PackMode" )
        .value( "None_", club::halo::PackMode::None )
        .value( "GuardedSPA", club::halo::PackMode::GuardedSPA )
        .value( "BottomKBestFit", club::halo::PackMode::BottomKBestFit )
        .value( "ExactSPABestFit", club::halo::PackMode::ExactSPABestFit );

    m.def( "reorder2",
           &reorder2_from_mtx,
           "mtx_path"_a,
           "W"_a = 4,
           "max_iters"_a = 4,
           "Load a Matrix Market file, run the 2-sided CLUB reordering "
           "(reorder2) with the given parameters, and return the cumulative "
           "row permutation as a list of 0-based indices." );
    m.def( "multilevel_mask",
           &mask_multilevel_from_mtx,
           "mtx_path"_a,
           "Ws"_a = std::vector<size_t>{ 16, 8, 4, 1 },
           "Load a Matrix Market file, run the multi-level CLUB masking "
           "(mask_multilevel) over the given window sizes and return the row "
           "permutation as a list of 0-based indices." );
    m.def( "hybrid",
           &hybrid_from_mtx,
           "mtx_path"_a,
           "W"_a = 32,
           "W_block"_a = 32,
           "lookahead_C"_a = 64,
           "hub_frac"_a = 0.05,
           "Load a Matrix Market file, run the 3-stage hybrid CLUB reordering "
           "(reorder_hybrid: MinHash micro-clustering + bipartite macro-RCM + "
           "SIMD Jaccard slab packing), and return the row permutation as a "
           "list of 0-based indices." );
    m.def( "halo",
           &halo_from_mtx,
           "mtx_path"_a,
           "b"_a = 8,
           "K"_a = 8,
           "W"_a = 16,
           "lambda_guard"_a = 0.5,
           "hub_frac"_a = 0.005,
           "sketch_type"_a = "BottomKFractional",
           "pack_mode"_a = "BottomKBestFit",
           "M_open"_a = 16,
           "open_theta"_a = 0.15,
           "score_by_jaccard"_a = true,
           "precompress_tiles"_a = true,
           "partition_mode"_a = false,
           "part_levels"_a = 6,
           "fm_passes"_a = 5,
           "part_eps"_a = 0.05,
           "max_bal_penalty"_a = 6,
           "strict_nnz_balance"_a = false,
           "symmetric"_a = false,
           "seed"_a = 0x243f6a8885a308d3ULL,
           "Load a Matrix Market file, run the unified HALO pipeline "
           "(HALO-Block by default, HALO-Part when partition_mode=true), "
           "and return row/col permutations plus block and timing stats." );
    m.def( "halo_partition",
           &halo_partition_from_mtx,
           "mtx_path"_a,
           "b"_a = 8,
           "K"_a = 8,
           "W"_a = 16,
           "lambda_guard"_a = 0.5,
           "hub_frac"_a = 0.005,
           "part_levels"_a = 6,
           "fm_passes"_a = 5,
           "part_eps"_a = 0.05,
           "max_bal_penalty"_a = 6,
           "strict_nnz_balance"_a = false,
           "sketch_type"_a = "BottomKFractional",
           "symmetric"_a = false,
           "seed"_a = 0x243f6a8885a308d3ULL,
           "Load a Matrix Market file, run HALO-Part (Algorithm 2 dyadic "
           "k-way partitioning), and return row/col permutations plus stats." );
}
