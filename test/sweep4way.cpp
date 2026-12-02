#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <sys/resource.h>
#include <vector>

#include "club/halo.hpp"
#include "club/matrices.hpp"

namespace fs = std::filesystem;
using namespace club;
using namespace club::halo;
using namespace club::halo::detail;

namespace {

    double peak_rss_mb() {
        struct rusage ru {};
        if ( getrusage( RUSAGE_SELF, &ru ) == 0 ) {
            // On Linux ru_maxrss is in kilobytes
            return static_cast<double>( ru.ru_maxrss ) / 1024.0;
        }
        return 0.0;
    }

    struct CsvRow {
        std::string ablation;
        std::string matrix;
        size_t rows = 0;
        size_t cols = 0;
        size_t nnz = 0;
        double mean_deg = 0.0;
        size_t b = 8;
        size_t K = 8;
        size_t M_open = 16;
        double open_theta = 0.15;
        double hub_frac = 0.005;
        std::string sketch_type;
        std::string pack_mode;
        int score_by_jaccard = 1;
        size_t ntiles = 0;
        size_t min_tile_blocks = 0;
        size_t utopian_blocks = 0;
        double psi = 0.0;
        double delta_hw = 0.0;
        double delta_max = 0.0;
        double sketch_ms = 0.0;
        double wave_ms = 0.0;
        double pack_ms = 0.0;
        double endtoend_ms = 0.0;
        double rss_mb = 0.0;
    };

    // Ablation 2 concentration diagnostic: samples `n_pairs` random non-empty row pairs
    // and logs exact fractional Jaccard J_frac(r, r') vs J_hat_K(r, r') for K in {4,8,16,32}.
    void sample_concentration_pairs( const CSR<float, int>& A,
                                     const std::string& mname,
                                     double hub_frac,
                                     uint64_t seed,
                                     size_t n_pairs,
                                     std::ofstream& conc_out ) {
        const size_t N = static_cast<size_t>( A.rows );
        const size_t M = static_cast<size_t>( A.cols );
        const size_t nnz = A.col_ind.size();
        if ( N < 2 || M == 0 || nnz == 0 )
            return;

        std::vector<size_t> rdeg, cdeg;
        row_degrees( A, rdeg );
        col_degrees_streaming( A, cdeg );
        double c_mn, c_sd;
        degree_stats( cdeg, c_mn, c_sd );
        const size_t tau_col = compute_hub_tau( cdeg, c_mn, c_sd, hub_frac, 64 );

        Bitset is_hub_col( M );
        if ( tau_col < std::numeric_limits<size_t>::max() ) {
            for ( size_t c = 0; c < M; ++c )
                if ( cdeg[c] >= tau_col )
                    is_hub_col.set( c );
        }

        std::vector<BottomKSketch<4>> sk4;
        std::vector<BottomKSketch<8>> sk8;
        std::vector<BottomKSketch<16>> sk16;
        std::vector<BottomKSketch<32>> sk32;
        build_col_bottomk_sketches<4>( A, is_hub_col, cdeg, seed, false, 4, true, sk4 );
        build_col_bottomk_sketches<8>( A, is_hub_col, cdeg, seed, false, 8, true, sk8 );
        build_col_bottomk_sketches<16>( A, is_hub_col, cdeg, seed, false, 16, true, sk16 );
        build_col_bottomk_sketches<32>( A, is_hub_col, cdeg, seed, false, 32, true, sk32 );

        std::vector<uint32_t> active;
        active.reserve( N );
        for ( size_t r = 0; r < N; ++r )
            if ( rdeg[r] > 0 )
                active.push_back( static_cast<uint32_t>( r ) );
        if ( active.size() < 2 )
            return;

        std::mt19937_64 rng( 1337 );
        std::uniform_int_distribution<size_t> dist( 0, active.size() - 1 );
        std::vector<uint32_t> stamp( M, 0 );
        uint32_t cur = 0;

        for ( size_t s = 0; s < n_pairs; ++s ) {
            uint32_t r1 = active[dist( rng )];
            uint32_t r2 = active[dist( rng )];
            if ( r1 == r2 )
                continue;
            if ( ++cur == 0 ) {
                std::fill( stamp.begin(), stamp.end(), 0 );
                cur = 1;
            }
            double w1 = 0.0, w2 = 0.0, wi = 0.0;
            for ( int k = A.row_ptr[r1]; k < A.row_ptr[r1 + 1]; ++k ) {
                size_t c = static_cast<size_t>( A.col_ind[k] );
                if ( is_hub_col.test( c ) || stamp[c] == cur )
                    continue;
                stamp[c] = cur;
                w1 += 1.0 / static_cast<double>( std::max<size_t>( 1, cdeg[c] ) );
            }
            const uint32_t cur2 = ++cur == 0 ? ( std::fill( stamp.begin(), stamp.end(), 0 ), 1U )
                                             : cur;
            (void)cur2;
            // Re-stamp r1 with tag `t1`, track seen in r2 with `t2`
            if ( cur + 2 == 0 ) {
                std::fill( stamp.begin(), stamp.end(), 0 );
                cur = 1;
            }
            const uint32_t tag1 = ++cur;
            const uint32_t tag2 = ++cur;
            w1 = 0.0;
            for ( int k = A.row_ptr[r1]; k < A.row_ptr[r1 + 1]; ++k ) {
                size_t c = static_cast<size_t>( A.col_ind[k] );
                if ( is_hub_col.test( c ) || stamp[c] == tag1 )
                    continue;
                stamp[c] = tag1;
                w1 += 1.0 / static_cast<double>( std::max<size_t>( 1, cdeg[c] ) );
            }
            for ( int k = A.row_ptr[r2]; k < A.row_ptr[r2 + 1]; ++k ) {
                size_t c = static_cast<size_t>( A.col_ind[k] );
                if ( is_hub_col.test( c ) || stamp[c] == tag2 )
                    continue;
                const double w = 1.0 / static_cast<double>( std::max<size_t>( 1, cdeg[c] ) );
                if ( stamp[c] == tag1 )
                    wi += w;
                stamp[c] = tag2;
                w2 += w;
            }
            const double wu = w1 + w2 - wi;
            const double j_exact = ( wu > 0.0 ) ? ( wi / wu ) : 0.0;
            const float j4 = bottomk_jaccard( sk4[r1], sk4[r2], 4 );
            const float j8 = bottomk_jaccard( sk8[r1], sk8[r2], 8 );
            const float j16 = bottomk_jaccard( sk16[r1], sk16[r2], 16 );
            const float j32 = bottomk_jaccard( sk32[r1], sk32[r2], 32 );
            conc_out << mname << "," << r1 << "," << r2 << "," << std::setprecision( 6 )
                     << j_exact << "," << j4 << "," << j8 << "," << j16 << "," << j32
                     << "\n";
        }
    }

} // namespace

int main( int argc, char** argv ) {
    std::vector<std::string> matrices;
    std::string output_csv = "results/halo_ablations.csv";
    std::string conc_csv = "";
    int n_reps = 3;
    bool scramble = false;
    uint64_t scramble_seed = 0x9e3779b97f4a7c15ULL;

    int argi = 1;
    while ( argi < argc ) {
        std::string a = argv[argi];
        if ( a == "-o" && argi + 1 < argc ) {
            output_csv = argv[++argi];
        } else if ( a == "--concentration-csv" && argi + 1 < argc ) {
            conc_csv = argv[++argi];
        } else if ( a == "--reps" && argi + 1 < argc ) {
            n_reps = std::max( 1, std::stoi( argv[++argi] ) );
        } else if ( a == "--scramble" ) {
            scramble = true;
        } else if ( a == "--scramble-seed" && argi + 1 < argc ) {
            scramble = true;
            scramble_seed = std::stoull( argv[++argi] );
        } else {
            matrices.push_back( a );
        }
        ++argi;
    }

    if ( matrices.empty() ) {
        const char* cur[] = {
            "3elt",       "bcspwr10",         "delaunay_n14", "cage8",
            "email-EuAll","wiki-Vote",        "ca-AstroPh",   "Pres_Poisson",
            "cant",       "barrier2-1",       "3dtube",       "coPapersCiteseer",
            "rma10",      "appu",             "nd12k",
        };
        const std::string base = "/data/matrices";
        for ( const char* name : cur ) {
            std::string p = base + "/" + name + "/" + name + ".mtx";
            std::string alt = base + "/" + name + "/" + name + "_coord.mtx";
            if ( !fs::exists( p ) && fs::exists( alt ) )
                p = alt;
            matrices.push_back( p );
        }
    }

    std::ofstream conc_out;
    if ( !conc_csv.empty() ) {
        fs::create_directories( fs::path( conc_csv ).parent_path() );
        conc_out.open( conc_csv );
        if ( conc_out.is_open() )
            conc_out << "matrix,r1,r2,j_exact,j_k4,j_k8,j_k16,j_k32\n";
    }

    struct CfgSpec {
        std::string ablation;
        Params p;
    };

    auto make_base = []() {
        Params p;
        p.b = 8;
        p.K = 8;
        p.M_open = 16;
        p.open_theta = 0.15;
        p.hub_frac = 0.005;
        p.sketch_type = SketchType::BottomKFractional;
        p.pack_mode = PackMode::BottomKBestFit;
        p.score_by_jaccard = true;
        p.precompress_tiles = false; // single-pass controlled ablations
        return p;
    };

    std::vector<CfgSpec> specs;

    // Ablation 1: Sketch Design, Weighting & Variance Normalization
    {
        Params p = make_base();
        p.sketch_type = SketchType::None;
        specs.push_back( { "A1_NoSketch", p } );
    }
    {
        Params p = make_base();
        p.sketch_type = SketchType::Sketch128Legacy;
        p.pack_mode = PackMode::GuardedSPA;
        specs.push_back( { "A1_Legacy_Sketch128", p } );
    }
    {
        Params p = make_base();
        p.sketch_type = SketchType::BottomKUnweighted;
        specs.push_back( { "A1_BottomK_Unweighted_Jaccard", p } );
    }
    {
        Params p = make_base();
        p.score_by_jaccard = false;
        specs.push_back( { "A1_BottomK_Fractional_RawWI", p } );
    }
    {
        Params p = make_base();
        specs.push_back( { "A1_BottomK_Fractional_Jaccard", p } );
    }

    // Ablation 2: Sketch Capacity K in {4, 8, 16, 32}
    for ( size_t K : { size_t( 4 ), size_t( 8 ), size_t( 16 ), size_t( 32 ) } ) {
        Params p = make_base();
        p.K = K;
        specs.push_back( { "A2_Capacity_K" + std::to_string( K ), p } );
    }

    // Ablation 3: Packing Architecture & Pool Scaling
    {
        Params p = make_base();
        p.pack_mode = PackMode::None;
        p.M_open = 1;
        p.W = 0;
        specs.push_back( { "A3_Wavefront_Only", p } );
    }
    {
        Params p = make_base();
        p.pack_mode = PackMode::GuardedSPA;
        p.W = 16;
        specs.push_back( { "A3_GuardedSPA_1Stripe", p } );
    }
    for ( size_t M : { size_t( 4 ), size_t( 8 ), size_t( 16 ), size_t( 32 ) } ) {
        for ( double th : { 0.0, 0.10, 0.15, 0.25 } ) {
            Params p = make_base();
            p.M_open = M;
            p.open_theta = th;
            std::ostringstream tag;
            tag << "A3_BottomK_BestFit_M" << M << "_th" << std::fixed
                << std::setprecision( 2 ) << th;
            specs.push_back( { tag.str(), p } );
        }
    }
    {
        Params p = make_base();
        p.pack_mode = PackMode::ExactSPABestFit;
        p.M_open = 16;
        specs.push_back( { "A3_ExactSPA_BestFit", p } );
    }

    // Ablation 4: Hub Decoupling Sensitivity
    for ( double hf : { 0.0, 0.001, 0.005, 0.02, 0.10 } ) {
        Params p = make_base();
        p.hub_frac = hf;
        std::ostringstream tag;
        tag << "A4_HubFrac_" << std::fixed << std::setprecision( 3 ) << hf;
        specs.push_back( { tag.str(), p } );
    }

    std::vector<CsvRow> rows_out;

    for ( const auto& mpath : matrices ) {
        fs::path fp( mpath );
        if ( !fs::is_regular_file( fp ) ) {
            std::cerr << "[skip] not a file: " << mpath << "\n";
            continue;
        }
        std::string mname = fp.stem().string();

        std::ifstream infile( mpath );
        if ( !infile.is_open() ) {
            std::cerr << "[skip] cannot open: " << mpath << "\n";
            continue;
        }
        CSR<float, int> A_orig;
        A_orig.read_from_mtx( infile );
        infile.close();
        if ( A_orig.rows == 0 ) {
            std::cerr << "[skip] empty: " << mpath << "\n";
            continue;
        }

        const size_t N = static_cast<size_t>( A_orig.rows );
        const size_t M = static_cast<size_t>( A_orig.cols );
        const size_t nnz = A_orig.col_ind.size();
        const double mean_deg = static_cast<double>( nnz ) / static_cast<double>( N );
        const bool exact_sym = is_structurally_symmetric_exact( A_orig );

        // Optional deterministic random scramble (eliminates SuiteSparse input-ID leakage)
        if ( scramble ) {
            uint64_t h = scramble_seed;
            for ( unsigned char ch : mname )
                h = splitmix64( h ^ static_cast<uint64_t>( ch ) );
            std::mt19937_64 rng( h );
            std::vector<size_t> pr( N );
            std::iota( pr.begin(), pr.end(), 0 );
            std::shuffle( pr.begin(), pr.end(), rng );
            apply_row_perm( A_orig, pr );
            if ( exact_sym ) {
                apply_col_perm( A_orig, pr );
            } else {
                std::vector<size_t> pc( M );
                std::iota( pc.begin(), pc.end(), 0 );
                std::shuffle( pc.begin(), pc.end(), rng );
                apply_col_perm( A_orig, pc );
            }
        }

        std::cout << "[" << mname << "] N=" << N << " M=" << M << " nnz=" << nnz
                  << " sym=" << exact_sym << " scrambled=" << scramble << std::endl;

        if ( conc_out.is_open() ) {
            sample_concentration_pairs(
                A_orig, mname, 0.005, 0x243f6a8885a308d3ULL, 10000, conc_out );
        }

        for ( const auto& spec : specs ) {
            Stats best_st;
            double best_ms = std::numeric_limits<double>::max();
            for ( int rep = 0; rep < n_reps; ++rep ) {
                CSR<float, int> A_run = A_orig;
                Params p_run = spec.p;
                p_run.symmetric = exact_sym;
                Stats st;
                if ( exact_sym ) {
                    reorder_symmetric( A_run, p_run, nullptr, &st );
                } else {
                    reorder_rectangular( A_run, p_run, nullptr, nullptr, &st );
                }
                if ( st.endtoend_ms < best_ms ) {
                    best_ms = st.endtoend_ms;
                    best_st = st;
                }
            }

            CsvRow row;
            row.ablation = spec.ablation;
            row.matrix = mname;
            row.rows = N;
            row.cols = M;
            row.nnz = nnz;
            row.mean_deg = mean_deg;
            row.b = spec.p.b;
            row.K = spec.p.K;
            row.M_open = spec.p.M_open;
            row.open_theta = spec.p.open_theta;
            row.hub_frac = spec.p.hub_frac;
            row.sketch_type = sketch_type_name( spec.p.sketch_type );
            row.pack_mode = pack_mode_name( spec.p.pack_mode );
            row.score_by_jaccard = spec.p.score_by_jaccard ? 1 : 0;
            row.ntiles = best_st.ntiles;
            row.min_tile_blocks = best_st.min_tile_blocks;
            row.utopian_blocks = best_st.utopian_blocks;
            row.psi = best_st.psi;
            row.delta_hw = best_st.delta_hw;
            row.delta_max = best_st.delta_max;
            row.sketch_ms = best_st.sketch_ms;
            row.wave_ms = best_st.wave_ms;
            row.pack_ms = best_st.pack_ms;
            row.endtoend_ms = best_st.endtoend_ms;
            row.rss_mb = peak_rss_mb();
            rows_out.push_back( row );
        }
    }

    if ( !fs::path( output_csv ).parent_path().empty() )
        fs::create_directories( fs::path( output_csv ).parent_path() );
    std::ofstream out( output_csv );
    if ( !out.is_open() ) {
        std::cerr << "Error: cannot write " << output_csv << "\n";
        return 1;
    }

    // Exact standard CSV schema from Plan.md Part III
    out << "ablation,matrix,rows,cols,nnz,mean_deg,b,K,M_open,open_theta,hub_frac,"
           "sketch_type,pack_mode,score_by_jaccard,ntiles,min_tile_blocks,utopian_blocks,"
           "psi,delta_hw,delta_max,sketch_ms,wave_ms,pack_ms,endtoend_ms,peak_rss_mb\n";

    for ( const auto& r : rows_out ) {
        out << r.ablation << "," << r.matrix << "," << r.rows << "," << r.cols << ","
            << r.nnz << "," << std::setprecision( 6 ) << r.mean_deg << "," << r.b << ","
            << r.K << "," << r.M_open << "," << r.open_theta << "," << r.hub_frac << ","
            << r.sketch_type << "," << r.pack_mode << "," << r.score_by_jaccard << ","
            << r.ntiles << "," << r.min_tile_blocks << "," << r.utopian_blocks << ","
            << std::setprecision( 6 ) << r.psi << "," << r.delta_hw << "," << r.delta_max
            << "," << std::setprecision( 4 ) << r.sketch_ms << "," << r.wave_ms << ","
            << r.pack_ms << "," << r.endtoend_ms << "," << std::setprecision( 2 )
            << r.rss_mb << "\n";
    }
    out.close();
    std::cout << "Ablation CSV written to " << output_csv << " (" << rows_out.size()
              << " rows)\n";
    return 0;
}
