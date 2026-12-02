#include <algorithm>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "club/halo.hpp"

namespace {

    using CSR = club::CSR<float, int>;

    bool verify_perm( const std::vector<size_t>& p, size_t n, const char* label ) {
        if ( p.size() != n ) {
            std::printf( "FAIL %s: len %zu != %zu\n", label, p.size(), n );
            return false;
        }
        std::vector<char> seen( n, 0 );
        for ( size_t x : p ) {
            if ( x >= n || seen[x] ) {
                std::printf( "FAIL %s: invalid/dup index %zu\n", label, x );
                return false;
            }
            seen[x] = 1;
        }
        return true;
    }

    bool verify_csr_sorted( const CSR& A, size_t expected_nnz, const char* label ) {
        if ( A.col_ind.size() != expected_nnz ) {
            std::printf( "FAIL %s: nnz %zu != %zu\n",
                         label,
                         A.col_ind.size(),
                         expected_nnz );
            return false;
        }
        for ( int r = 0; r < A.rows; ++r ) {
            for ( int k = A.row_ptr[r]; k + 1 < A.row_ptr[r + 1]; ++k ) {
                if ( A.col_ind[k] >= A.col_ind[k + 1] ) {
                    std::printf( "FAIL %s: unsorted row %d\n", label, r );
                    return false;
                }
            }
        }
        return true;
    }

    CSR make_blocky_matrix( size_t G, size_t b, bool make_symmetric ) {
        const size_t N = G * b;
        const size_t M = make_symmetric ? N : ( G * b + 16 );
        std::mt19937_64 rng( 42 );
        std::vector<std::vector<int>> rows( N );
        for ( size_t g = 0; g < G; ++g ) {
            for ( size_t i = 0; i < b; ++i ) {
                const size_t r = g * b + i;
                for ( size_t j = 0; j < b; ++j ) {
                    const size_t c = g * b + j;
                    rows[r].push_back( static_cast<int>( c ) );
                    if ( make_symmetric && r != c )
                        rows[c].push_back( static_cast<int>( r ) );
                }
                for ( int t = 0; t < 2; ++t ) {
                    const size_t c = rng() % M;
                    rows[r].push_back( static_cast<int>( c ) );
                    if ( make_symmetric && c < N && r != c )
                        rows[c].push_back( static_cast<int>( r ) );
                }
            }
        }
        // Dense hub row/col 0
        for ( size_t j = 0; j < M; ++j ) {
            rows[0].push_back( static_cast<int>( j ) );
            if ( make_symmetric && j < N && j != 0 )
                rows[j].push_back( 0 );
        }
        for ( size_t i = 0; i < N; ++i ) {
            rows[i].push_back( 0 );
        }

        // Random permutation to hide block structure
        std::vector<size_t> rs( N ), cs( M );
        std::iota( rs.begin(), rs.end(), 0 );
        std::shuffle( rs.begin(), rs.end(), rng );
        if ( make_symmetric ) {
            cs = rs;
        } else {
            std::iota( cs.begin(), cs.end(), 0 );
            std::shuffle( cs.begin(), cs.end(), rng );
        }

        std::vector<size_t> cs_inv( M );
        for ( size_t j = 0; j < M; ++j )
            cs_inv[cs[j]] = j;

        CSR A;
        A.rows = static_cast<int>( N );
        A.cols = static_cast<int>( M );
        A.pattern_only = true;
        A.row_ptr.assign( N + 1, 0 );
        std::vector<std::vector<int>> shuf( N );
        for ( size_t i = 0; i < N; ++i ) {
            for ( int c : rows[rs[i]] )
                shuf[i].push_back( static_cast<int>( cs_inv[static_cast<size_t>( c )] ) );
            std::sort( shuf[i].begin(), shuf[i].end() );
            shuf[i].erase( std::unique( shuf[i].begin(), shuf[i].end() ), shuf[i].end() );
            A.row_ptr[i + 1] = A.row_ptr[i] + static_cast<int>( shuf[i].size() );
        }
        A.col_ind.resize( static_cast<size_t>( A.row_ptr[N] ) );
        for ( size_t i = 0; i < N; ++i )
            std::copy( shuf[i].begin(), shuf[i].end(), A.col_ind.begin() + A.row_ptr[i] );
        A.nzcount.assign( N, 0 );
        for ( size_t i = 0; i < N; ++i )
            A.nzcount[i] = A.row_ptr[i + 1] - A.row_ptr[i];
        return A;
    }

} // namespace

int main() {
    using namespace club::halo;

    const size_t G = 40, b = 8;
    const CSR base_rect = make_blocky_matrix( G, b, false );
    const CSR base_sym = make_blocky_matrix( G, b, true );

    // 1. Verify exact symmetry check catches subtle unsymmetry & Eulerian cycles
    if ( !detail::is_structurally_symmetric_exact( base_sym ) ) {
        std::printf( "FAIL: base_sym not detected as symmetric\n" );
        return 1;
    }
    {
        // Nearly-symmetric matrix: remove a single off-diagonal entry (99.98% symmetric)
        CSR almost_sym = base_sym;
        for ( int r = 1; r < almost_sym.rows; ++r ) {
            bool dropped = false;
            for ( int k = almost_sym.row_ptr[r]; k < almost_sym.row_ptr[r + 1]; ++k ) {
                if ( almost_sym.col_ind[k] != r ) {
                    almost_sym.col_ind.erase( almost_sym.col_ind.begin() + k );
                    for ( int rr = r + 1; rr <= almost_sym.rows; ++rr )
                        --almost_sym.row_ptr[rr];
                    --almost_sym.nzcount[r];
                    dropped = true;
                    break;
                }
            }
            if ( dropped )
                break;
        }
        if ( detail::is_structurally_symmetric_exact( almost_sym ) ) {
            std::printf( "FAIL: 99.98%% symmetric matrix falsely marked symmetric\n" );
            return 1;
        }

        // Directed cycle (rdeg[v] == cdeg[v] == 1 everywhere, but unsymmetric!)
        CSR dir_cycle;
        dir_cycle.rows = 32;
        dir_cycle.cols = 32;
        dir_cycle.pattern_only = true;
        dir_cycle.row_ptr.resize( 33 );
        dir_cycle.col_ind.resize( 32 );
        dir_cycle.nzcount.assign( 32, 1 );
        for ( int i = 0; i < 32; ++i ) {
            dir_cycle.row_ptr[i] = i;
            dir_cycle.col_ind[i] = ( i + 1 ) % 32;
        }
        dir_cycle.row_ptr[32] = 32;
        if ( detail::is_structurally_symmetric_exact( dir_cycle ) ) {
            std::printf( "FAIL: directed cycle falsely marked symmetric\n" );
            return 1;
        }
    }

    // 2. Sweep all SketchTypes and PackModes on both rectangular and symmetric CSRs
    const size_t before_rect = club::count_nonzero_blocks( base_rect, b, b );
    const size_t before_sym = club::count_nonzero_blocks( base_sym, b, b );

    const SketchType sketches[] = { SketchType::None,
                                    SketchType::Sketch128Legacy,
                                    SketchType::BottomKUnweighted,
                                    SketchType::BottomKFractional };
    const PackMode packs[] = { PackMode::None,
                               PackMode::GuardedSPA,
                               PackMode::BottomKBestFit,
                               PackMode::ExactSPABestFit };

    for ( SketchType st_type : sketches ) {
        for ( PackMode pm_type : packs ) {
            Params p;
            p.b = b;
            p.K = 8;
            p.sketch_type = st_type;
            p.pack_mode = pm_type;
            p.M_open = 16;
            p.open_theta = 0.15;

            CSR A_rect = base_rect;
            Stats st_r;
            std::vector<size_t> rp, cp;
            reorder( A_rect, p, &rp, &cp, &st_r );
            const size_t after_r = club::count_nonzero_blocks( A_rect, b, b );
            if ( !verify_perm( rp, static_cast<size_t>( A_rect.rows ), "rect_rp" ) ||
                 !verify_perm( cp, static_cast<size_t>( A_rect.cols ), "rect_cp" ) ||
                 !verify_csr_sorted( A_rect, base_rect.col_ind.size(), "rect_csr" ) )
                return 1;
            if ( st_r.ntiles != after_r || after_r > before_rect ) {
                std::printf( "FAIL rect (%s, %s): before=%zu after=%zu st.ntiles=%zu\n",
                             sketch_type_name( st_type ),
                             pack_mode_name( pm_type ),
                             before_rect,
                             after_r,
                             st_r.ntiles );
                return 1;
            }

            CSR A_sym = base_sym;
            Stats st_s;
            std::vector<size_t> sp, sq;
            reorder( A_sym, p, &sp, &sq, &st_s );
            const size_t after_s = club::count_nonzero_blocks( A_sym, b, b );
            if ( sp != sq ||
                 !verify_perm( sp, static_cast<size_t>( A_sym.rows ), "sym_p" ) ||
                 !verify_csr_sorted( A_sym, base_sym.col_ind.size(), "sym_csr" ) )
                return 1;
            if ( st_s.ntiles != after_s || after_s > before_sym ) {
                std::printf( "FAIL sym (%s, %s): before=%zu after=%zu st.ntiles=%zu\n",
                             sketch_type_name( st_type ),
                             pack_mode_name( pm_type ),
                             before_sym,
                             after_s,
                             st_s.ntiles );
                return 1;
            }
        }
    }

    // 3. Test K in {4, 8, 16, 32} and hub_frac = 0.0 (no hub filter)
    for ( size_t K : { size_t( 4 ), size_t( 8 ), size_t( 16 ), size_t( 32 ) } ) {
        Params p;
        p.b = b;
        p.K = K;
        p.hub_frac = ( K == 4 ) ? 0.0 : 0.005;
        p.precompress_tiles = false;
        CSR A = base_sym;
        Stats st;
        std::vector<size_t> rp, cp;
        reorder( A, p, &rp, &cp, &st );
        if ( K == 4 && st.n_hub_rows != 0 ) {
            std::printf( "FAIL hub_frac=0.0 produced %zu hubs\n", st.n_hub_rows );
            return 1;
        }
        if ( !verify_perm( rp, static_cast<size_t>( A.rows ), "K_sweep" ) ||
             !verify_csr_sorted( A, base_sym.col_ind.size(), "K_sweep_csr" ) )
            return 1;
    }

    // 4. Test HALO-Part (Algorithm 2) across all 4 Ablation 5 configurations + deep L=7
    struct PartCfg {
        size_t levels;
        size_t fm_passes;
        int32_t max_bal_pen;
        bool strict_bal;
    };
    const PartCfg part_cfgs[] = {
        { 4, 0, 6, false },  // Affinity order only
        { 4, 5, -1, false }, // FM only, no equilibration
        { 4, 5, 6, false },  // Cut-guarded equilibration (default)
        { 4, 5, 6, true },   // Legacy strict equilibration
        { 7, 3, 6, false },  // Deep dyadic levels > 6
    };
    for ( const auto& cfg : part_cfgs ) {
        Params p;
        p.b = b;
        p.K = 8;
        p.part_levels = cfg.levels;
        p.fm_passes = cfg.fm_passes;
        p.max_bal_penalty = cfg.max_bal_pen;
        p.strict_nnz_balance = cfg.strict_bal;

        CSR A = base_sym;
        Stats st;
        std::vector<size_t> rp, cp;
        reorder_partition( A, p, &rp, &cp, &st );
        if ( !verify_perm( rp, static_cast<size_t>( A.rows ), "part_rp" ) ||
             !verify_csr_sorted( A, base_sym.col_ind.size(), "part_csr" ) )
            return 1;
    }

    // Report default HALO-Block result
    CSR A_def = base_sym;
    Params p_def;
    Stats st_def;
    auto t0 = std::chrono::high_resolution_clock::now();
    reorder( A_def, p_def, nullptr, nullptr, &st_def );
    auto t1 = std::chrono::high_resolution_clock::now();
    const double ms = std::chrono::duration<double, std::milli>( t1 - t0 ).count();
    std::printf(
        "N=%d M=%d nnz=%zu before=%zu after=%zu psi=%.3f delta_hw=%.3f ms=%.2f\n",
        A_def.rows,
        A_def.cols,
        A_def.col_ind.size(),
        before_sym,
        st_def.ntiles,
        st_def.psi,
        st_def.delta_hw,
        ms );
    std::printf( "HALO smoke PASS\n" );
    return 0;
}
