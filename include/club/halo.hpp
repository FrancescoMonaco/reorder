#pragma once
// halo.hpp — HALO: Hub-Aware Sublinear Sketch-Guided Ordering & Partitioning.
//
// Unified Fractional-Degree Bottom-K Sketch Framework:
//   - Algorithm 1 / HALO-Block (`p.partition_mode = false`, default):
//       Optimizes b x b hardware tile density (`ntiles`, packing overhead Psi)
//       via hub-decoupled column-level Bottom-K priority sketching for global
//       wavefront traversal, followed by column-tile-level Bottom-K priority
//       sketching and occupancy-scaled Best-Fit multi-stripe packing.
//   - Algorithm 2 / HALO-Part (`p.partition_mode = true` or `reorder_partition`):
//       Optimizes k-way edge/hyperedge cut and nonzero row-block balance across
//       dyadic slices (k = 2^L) via Bottom-K Max-Affinity Community Ordering,
//       live-gain FM bisection, and cut-guarded nonzero equilibration.

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#if defined( __SSE2__ ) || defined( _M_X64 ) || defined( _M_AMD64 )
#include <emmintrin.h>
#endif
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "club/expect.hpp"
#include "club/logging.hpp"
#include "club/matrices.hpp"
#include "club/metrics.hpp"
#include "omp.h"

namespace club::halo {

    enum class SketchType : uint8_t {
        None,
        Sketch128Legacy,
        BottomKUnweighted,
        BottomKFractional
    };

    enum class PackMode : uint8_t {
        None,
        GuardedSPA,
        BottomKBestFit,
        ExactSPABestFit
    };

    inline const char* sketch_type_name( SketchType t ) noexcept {
        switch ( t ) {
        case SketchType::None:
            return "None";
        case SketchType::Sketch128Legacy:
            return "Sketch128Legacy";
        case SketchType::BottomKUnweighted:
            return "BottomKUnweighted";
        case SketchType::BottomKFractional:
            return "BottomKFractional";
        }
        return "BottomKFractional";
    }

    inline SketchType parse_sketch_type( const std::string& s ) {
        if ( s == "none" || s == "None" || s == "NONE" )
            return SketchType::None;
        if ( s == "sketch128" || s == "Sketch128Legacy" || s == "legacy" )
            return SketchType::Sketch128Legacy;
        if ( s == "unweighted" || s == "BottomKUnweighted" || s == "bottomk_unweighted" )
            return SketchType::BottomKUnweighted;
        if ( s == "fractional" || s == "BottomKFractional" || s == "bottomk_fractional" )
            return SketchType::BottomKFractional;
        throw std::invalid_argument( "Unknown HALO SketchType: " + s );
    }

    inline const char* pack_mode_name( PackMode m ) noexcept {
        switch ( m ) {
        case PackMode::None:
            return "None";
        case PackMode::GuardedSPA:
            return "GuardedSPA";
        case PackMode::BottomKBestFit:
            return "BottomKBestFit";
        case PackMode::ExactSPABestFit:
            return "ExactSPABestFit";
        }
        return "BottomKBestFit";
    }

    inline PackMode parse_pack_mode( const std::string& s ) {
        if ( s == "none" || s == "None" || s == "NONE" || s == "wavefront" )
            return PackMode::None;
        if ( s == "guarded_spa" || s == "GuardedSPA" || s == "guarded" )
            return PackMode::GuardedSPA;
        if ( s == "bottomk" || s == "BottomKBestFit" || s == "bottomk_bestfit" )
            return PackMode::BottomKBestFit;
        if ( s == "exact_spa" || s == "ExactSPABestFit" || s == "exact_spa_bestfit" )
            return PackMode::ExactSPABestFit;
        throw std::invalid_argument( "Unknown HALO PackMode: " + s );
    }

    struct Params {
        size_t b = 8;                        // hardware tile dim H = W (power of two: 4, 8, 16)
        size_t K = 8;                        // bottom-K sketch capacity (4, 8, 16, 32)
        double hub_frac = 0.005;             // top-fraction hub cutoff (0.0 disables hub filter)
        uint64_t seed = 0x243f6a8885a308d3ULL;

        // Sketch & Packing (Algorithm 1)
        SketchType sketch_type = SketchType::BottomKFractional;
        PackMode pack_mode = PackMode::BottomKBestFit;
        size_t M_open = 16;                  // open stripe pool size
        double open_theta = 0.15;            // size-scaled open threshold theta / (|R|+1)
        bool score_by_jaccard = true;        // true: W_I / W_U; false: raw W_I (ablation)
        double lambda = 0.5;                 // GuardedSPA slack
        size_t W = 16;                       // GuardedSPA lookahead window
        bool precompress_tiles = true;       // Stage-2 stripe-coherent column tile refinement

        // Partitioning (Algorithm 2)
        bool partition_mode = false;
        size_t part_levels = 6;              // k = 2^L (when part_k == 0)
        size_t part_k = 0;                   // explicit arbitrary k >= 2 (overrides part_levels when > 0)
        bool multilevel_part = true;         // true: parallel Deep Multilevel Bottom-K + k-way LP; false: legacy dyadic FM
        size_t fm_passes = 5;                // 0 = Affinity Order Only (Ablation 5)
        double part_eps = 0.05;              // target overall imbalance epsilon
        int32_t max_bal_penalty = 6;         // max cut loss in Phase-B (<0 disables Phase-B)
        bool strict_nnz_balance = false;     // true = legacy unguarded min_g=-100000 tier
        bool part_leaf_pack = true;          // intra-partition BottomKBestFit leaf packing (preserves k-way cut/imbalance)

        // Symmetry gate (Algorithm 2 nnz consistency):
        // when true, caller guarantees structural symmetry for square A;
        // otherwise reorder() verifies exact structural symmetry before reorder_symmetric.
        bool symmetric = false;
    };

    struct Stats {
        size_t n_hub_rows = 0;
        size_t n_hub_cols = 0;
        size_t n_core_rows = 0;
        size_t n_core_cols = 0;
        size_t tau_row = 0;
        size_t tau_col = 0;
        size_t ntiles = 0;
        size_t min_tile_blocks = 0;          // column-tile packing lower bound B_min(T_C)
        size_t utopian_blocks = 0;           // ceil(nnz / b^2) utopian lower bound
        double psi = 0.0;                    // ntiles / min_tile_blocks (>= 1.0)
        double delta_hw = 0.0;               // nnz / (ntiles * b^2)
        double delta_max = 0.0;              // nnz / (min_tile_blocks * b^2)
        double sketch_ms = 0.0;              // global column sketch build time
        double wave_ms = 0.0;                // global traversal / partitioning time
        double pack_ms = 0.0;                // stripe packing (+ tile sketch) time
        double endtoend_ms = 0.0;            // total reordering time (excluding apply_*_perm)
    };

    struct Bitset {
        std::vector<uint64_t> w;
        Bitset() = default;
        explicit Bitset( size_t n ) : w( ( n + 63 ) / 64, 0 ) {}
        void resize( size_t n ) { w.assign( ( n + 63 ) / 64, 0 ); }
        inline void set_atomic( size_t i ) {
            __atomic_fetch_or( &w[i >> 6], 1ULL << ( i & 63 ), __ATOMIC_RELAXED );
        }
        inline void set( size_t i ) { w[i >> 6] |= 1ULL << ( i & 63 ); }
        inline bool test( size_t i ) const { return ( w[i >> 6] >> ( i & 63 ) ) & 1ULL; }
        size_t count() const {
            size_t c = 0;
            for ( uint64_t x : w )
                c += static_cast<size_t>( __builtin_popcountll( x ) );
            return c;
        }
    };

    namespace detail {

        inline double elapsed_ms( std::chrono::steady_clock::time_point t0,
                                  std::chrono::steady_clock::time_point t1 ) noexcept {
            return std::chrono::duration<double, std::milli>( t1 - t0 ).count();
        }

        inline int active_threads( size_t n, size_t nnz ) noexcept {
            const int max_p = omp_get_max_threads();
            if ( n < 4096 && nnz < 65536 )
                return 1;
            const size_t work = std::max( n, nnz / 16 );
            const int want = static_cast<int>( ( work + 8191 ) / 8192 );
            return std::clamp( want, 1, max_p );
        }

        inline uint64_t splitmix64( uint64_t x ) noexcept {
            x += 0x9e3779b97f4a7c15ULL;
            x = ( x ^ ( x >> 30 ) ) * 0xbf58476d1ce4e5b9ULL;
            x = ( x ^ ( x >> 27 ) ) * 0x94d049bb133111ebULL;
            return x ^ ( x >> 31 );
        }

        // Thorup's strongly 2-universal 64-bit multiply-shift scheme
        // (Dietzfelbinger et al. 1997; Thorup 2015, "High Speed Hashing for Integers and Strings"):
        // h_{a,b}(x) = floor((a * x + b mod 2^64) / 2^(64 - 24)) in [0, 2^24 - 1],
        // where `a` is an odd random 64-bit multiplier and `b` is a random 64-bit offset.
        struct ThorupMultShift24 {
            uint64_t a;
            uint64_t b;
            explicit ThorupMultShift24( uint64_t seed ) noexcept {
                a = splitmix64( seed ^ 0x9e3779b97f4a7c15ULL ) | 1ULL;
                b = splitmix64( seed ^ 0xbf58476d1ce4e5b9ULL );
            }
            inline uint32_t hash24( uint32_t x ) const noexcept {
                return static_cast<uint32_t>( ( a * static_cast<uint64_t>( x ) + b ) >> 40 );
            }
            inline float uniform_pos( uint32_t x ) const noexcept {
                constexpr float inv_2pow24 = 1.0f / 16777216.0f;
                return static_cast<float>( hash24( x ) + 1U ) * inv_2pow24;
            }
        };

        inline uint32_t mix32( uint32_t x ) noexcept {
            x ^= x >> 16;
            x *= 0x7feb352dU;
            x ^= x >> 15;
            x *= 0x846ca68bU;
            x ^= x >> 16;
            return x;
        }

        inline unsigned ilog2nz( size_t x ) noexcept {
            return x == 0 ? 0U : ( 63U - static_cast<unsigned>( __builtin_clzll( x ) ) );
        }

        // Legacy 16-byte One-Permutation / Stratified Priority Sketch (retained ONLY
        // behind SketchType::Sketch128Legacy for Ablation 1 comparisons).
        struct alignas( 16 ) Sketch128 {
            uint8_t reg[16] = { 0, 0, 0, 0, 0, 0, 0, 0,
                                0, 0, 0, 0, 0, 0, 0, 0 };
        };

        inline uint32_t overlap128( const Sketch128& a, const Sketch128& b ) noexcept {
#if defined( __SSE2__ ) || defined( _M_X64 ) || defined( _M_AMD64 )
            const __m128i va =
                _mm_load_si128( reinterpret_cast<const __m128i*>( &a.reg[0] ) );
            const __m128i vb =
                _mm_load_si128( reinterpret_cast<const __m128i*>( &b.reg[0] ) );
            const __m128i zero = _mm_setzero_si128();
            const __m128i eq = _mm_cmpeq_epi8( va, vb );
            const __m128i both_nonzero =
                _mm_andnot_si128( _mm_cmpeq_epi8( va, zero ), eq );
            const int mask = _mm_movemask_epi8( both_nonzero );
            return static_cast<uint32_t>(
                __builtin_popcount( static_cast<unsigned>( mask ) ) );
#else
            uint32_t ov = 0;
            for ( size_t i = 0; i < 16; ++i )
                ov += ( a.reg[i] != 0 && a.reg[i] == b.reg[i] ) ? 1U : 0U;
            return ov;
#endif
        }

        template <typename intT>
        inline void equal_nnz_range( const std::vector<intT>& row_ptr,
                                     size_t n,
                                     size_t nnz,
                                     int tid,
                                     int P,
                                     size_t& r_start,
                                     size_t& r_end ) {
            size_t lo_t = ( nnz * static_cast<size_t>( tid ) ) / static_cast<size_t>( P );
            size_t hi_t =
                ( nnz * static_cast<size_t>( tid + 1 ) ) / static_cast<size_t>( P );
            size_t lo = 0, hi = n;
            while ( lo < hi ) {
                size_t mid = lo + ( hi - lo ) / 2;
                if ( static_cast<size_t>( row_ptr[mid] ) < lo_t )
                    lo = mid + 1;
                else
                    hi = mid;
            }
            r_start = lo;
            lo = 0;
            hi = n;
            while ( lo < hi ) {
                size_t mid = lo + ( hi - lo ) / 2;
                if ( static_cast<size_t>( row_ptr[mid] ) < hi_t )
                    lo = mid + 1;
                else
                    hi = mid;
            }
            r_end = lo;
            if ( tid == 0 )
                r_start = 0;
            if ( tid == P - 1 )
                r_end = n;
            if ( r_end < r_start )
                r_end = r_start;
        }

        inline size_t adaptive_tau( double mean,
                                    double stdv,
                                    size_t q,
                                    size_t min_c ) {
            if ( stdv <= mean * 0.75 ) {
                return std::max<size_t>(
                    static_cast<size_t>( std::ceil( mean + 6.0 * stdv ) ), min_c * 4 );
            }
            double stat = mean + 4.0 * stdv;
            size_t t_stat =
                ( stat <= 0.0 ) ? min_c : static_cast<size_t>( std::ceil( stat ) );
            size_t floor_deg =
                std::max<size_t>( min_c, static_cast<size_t>( std::ceil( mean * 3.0 ) ) );
            return std::max( std::max( t_stat, q ), floor_deg );
        }

        inline size_t quantile_tau( const std::vector<size_t>& deg, double hub_frac ) {
            const size_t n = deg.size();
            if ( n == 0 || hub_frac <= 0.0 )
                return std::numeric_limits<size_t>::max();
            const double f = std::min( 0.5, std::max( 0.0, hub_frac ) );
            std::vector<size_t> samp;
            if ( n <= 131072 ) {
                samp = deg;
            } else {
                samp.reserve( 65536 );
                const size_t step = n / 65536;
                for ( size_t i = 0; i < n; i += step )
                    samp.push_back( deg[i] );
            }
            const size_t m = samp.size();
            const size_t k = std::clamp<size_t>(
                static_cast<size_t>( std::ceil( f * static_cast<double>( m ) ) ), 1, m );
            const size_t pos = m - k;
            std::nth_element( samp.begin(), samp.begin() + pos, samp.end() );
            return samp[pos];
        }

        // Hub cutoff supporting hub_frac == 0.0 (no hub filtering, Ablation 4),
        // regular-mesh protection at default hub_frac, and smooth quantile sensitivity
        // across hub_frac sweeps (e.g., {0.0, 0.001, 0.005, 0.02, 0.10}).
        inline size_t compute_hub_tau( const std::vector<size_t>& deg,
                                       double mean,
                                       double stdv,
                                       double hub_frac,
                                       size_t min_c = 64 ) {
            if ( deg.empty() || hub_frac <= 0.0 )
                return std::numeric_limits<size_t>::max();
            const size_t q = quantile_tau( deg, hub_frac );
            if ( stdv <= mean * 0.75 && hub_frac <= 0.01 ) {
                return std::max(
                    q,
                    std::max<size_t>( static_cast<size_t>( std::ceil( mean + 6.0 * stdv ) ),
                                      min_c * 4 ) );
            }
            if ( hub_frac > 0.01 ) {
                const size_t floor_deg = std::max<size_t>(
                    8, static_cast<size_t>( std::ceil( mean * 1.25 ) ) );
                return std::max( q, floor_deg );
            }
            const size_t floor_deg =
                std::max<size_t>( min_c, static_cast<size_t>( std::ceil( mean * 2.5 ) ) );
            return std::max( q, floor_deg );
        }

        struct Coalesce64 {
            static constexpr size_t CAP = 64;
            uint32_t keys[CAP];
            uint32_t cnts[CAP];
            uint8_t used[CAP];
            size_t n = 0;
            Coalesce64() {
                for ( size_t i = 0; i < CAP; ++i )
                    used[i] = 0;
            }
            inline void flush_into( std::vector<uint32_t>& g ) {
                for ( size_t i = 0; i < CAP; ++i ) {
                    if ( used[i] ) {
                        __atomic_fetch_add( &g[keys[i]], cnts[i], __ATOMIC_RELAXED );
                        used[i] = 0;
                    }
                }
                n = 0;
            }
            inline void bump( uint32_t c, std::vector<uint32_t>& g ) {
                size_t slot = static_cast<size_t>( mix32( c * 0x9e3779b1U ) ) & 63U;
                for ( size_t t = 0; t < 4; ++t ) {
                    size_t i = ( slot + t ) & 63U;
                    if ( used[i] && keys[i] == c ) {
                        ++cnts[i];
                        return;
                    }
                    if ( !used[i] ) {
                        used[i] = 1;
                        keys[i] = c;
                        cnts[i] = 1;
                        if ( ++n >= CAP )
                            flush_into( g );
                        return;
                    }
                }
                __atomic_fetch_add( &g[keys[slot]], cnts[slot], __ATOMIC_RELAXED );
                keys[slot] = c;
                cnts[slot] = 1;
            }
        };

        template <typename DataT, typename intT>
        inline void row_degrees( const CSR<DataT, intT>& A, std::vector<size_t>& out ) {
            const size_t N = static_cast<size_t>( A.rows );
            out.resize( N );
            const int P = active_threads( N, N );
#pragma omp parallel for schedule( static ) num_threads( P )
            for ( size_t r = 0; r < N; ++r )
                out[r] = static_cast<size_t>( A.row_ptr[r + 1] - A.row_ptr[r] );
        }

        template <typename DataT, typename intT>
        inline void col_degrees_streaming( const CSR<DataT, intT>& A,
                                           std::vector<size_t>& out ) {
            const size_t N = static_cast<size_t>( A.rows );
            const size_t M = static_cast<size_t>( A.cols );
            const size_t nnz = A.col_ind.size();
            out.assign( M, 0 );
            if ( M == 0 || nnz == 0 )
                return;
            const int P = active_threads( N, nnz );
            if ( P == 1 ) {
                std::vector<uint32_t> cdeg32( M, 0 );
                const intT* col_ind = A.col_ind.data();
                for ( size_t k = 0; k < nnz; ++k )
                    ++cdeg32[static_cast<size_t>( col_ind[k] )];
                for ( size_t c = 0; c < M; ++c )
                    out[c] = static_cast<size_t>( cdeg32[c] );
                return;
            }
            const bool use_tls = ( M <= 524288 );
            if ( use_tls ) {
                std::vector<std::vector<uint32_t>> tls( static_cast<size_t>( P ) );
#pragma omp parallel num_threads( P )
                {
                    const int tid = omp_get_thread_num();
                    size_t rs, re;
                    equal_nnz_range( A.row_ptr, N, nnz, tid, P, rs, re );
                    auto& loc = tls[static_cast<size_t>( tid )];
                    loc.assign( M, 0 );
                    const intT* col_ind = A.col_ind.data();
                    const size_t k_beg = static_cast<size_t>( A.row_ptr[rs] );
                    const size_t k_end = static_cast<size_t>( A.row_ptr[re] );
                    for ( size_t k = k_beg; k < k_end; ++k )
                        ++loc[static_cast<size_t>( col_ind[k] )];
                }
#pragma omp parallel for schedule( static ) num_threads( P )
                for ( size_t c = 0; c < M; ++c ) {
                    size_t sum = 0;
                    for ( int p = 0; p < P; ++p )
                        sum += tls[static_cast<size_t>( p )][c];
                    out[c] = sum;
                }
                return;
            }
            std::vector<uint32_t> cdeg32( M, 0 );
#pragma omp parallel num_threads( P )
            {
                const int tid = omp_get_thread_num();
                size_t rs, re;
                equal_nnz_range( A.row_ptr, N, nnz, tid, P, rs, re );
                Coalesce64 cache;
                for ( size_t r = rs; r < re; ++r ) {
                    for ( intT k = A.row_ptr[r]; k < A.row_ptr[r + 1]; ++k )
                        cache.bump( static_cast<uint32_t>( A.col_ind[k] ), cdeg32 );
                }
                cache.flush_into( cdeg32 );
            }
#pragma omp parallel for schedule( static ) num_threads( P )
            for ( size_t c = 0; c < M; ++c )
                out[c] = static_cast<size_t>( cdeg32[c] );
        }

        inline void degree_stats( const std::vector<size_t>& d,
                                  double& mean,
                                  double& stdv ) {
            const size_t n = d.size();
            if ( n == 0 ) {
                mean = 0.0;
                stdv = 0.0;
                return;
            }
            const int P = active_threads( n, n );
            double s = 0.0;
#pragma omp parallel for reduction( + : s ) schedule( static ) num_threads( P )
            for ( size_t i = 0; i < n; ++i )
                s += static_cast<double>( d[i] );
            mean = s / static_cast<double>( n );
            double v = 0.0;
#pragma omp parallel for reduction( + : v ) schedule( static ) num_threads( P )
            for ( size_t i = 0; i < n; ++i ) {
                double dd = static_cast<double>( d[i] ) - mean;
                v += dd * dd;
            }
            stdv = std::sqrt( v / static_cast<double>( n ) );
        }

        // Legacy 128-bit OPH sketch builder (used only when SketchType::Sketch128Legacy).
        template <typename DataT, typename intT>
        inline void build_row_sketches128( const CSR<DataT, intT>& A,
                                           const Bitset& is_hub_col,
                                           const std::vector<size_t>& col_deg,
                                           uint64_t seed,
                                           bool include_self,
                                           size_t K,
                                           std::vector<Sketch128>& out ) {
            const size_t N = static_cast<size_t>( A.rows );
            const size_t nnz = A.col_ind.size();
            out.resize( N );
            if ( N == 0 )
                return;
            const size_t K_bins = ( K <= 8 ) ? 8 : 16;
            const size_t kmask = K_bins - 1;
            const size_t col_lim = col_deg.size();
            const int P = active_threads( N, nnz );

#pragma omp parallel num_threads( P )
            {
                const int tid = omp_get_thread_num();
                size_t rs, re;
                equal_nnz_range( A.row_ptr, N, nnz, tid, P, rs, re );
                double best_r[16];
                uint8_t best_fp[16];

                for ( size_t r = rs; r < re; ++r ) {
                    for ( size_t i = 0; i < 16; ++i ) {
                        best_r[i] = std::numeric_limits<double>::max();
                        best_fp[i] = 0;
                    }

                    auto consider = [&]( size_t key, size_t deg_override ) {
                        const uint64_t h = splitmix64( key ^ seed );
                        const double u =
                            1.0 - static_cast<double>( h ) /
                                      ( static_cast<double>(
                                            std::numeric_limits<uint64_t>::max() ) +
                                        1.0 );
                        const double rv0 = -std::log( u ) * static_cast<double>( deg_override );

                        const size_t b0 = static_cast<size_t>( h ) & kmask;
                        const uint8_t raw0 = static_cast<uint8_t>( ( h >> 8 ) & 0xFFU );
                        const uint8_t fp0 = ( raw0 == 0 ) ? static_cast<uint8_t>( 1 ) : raw0;
                        if ( rv0 < best_r[b0] ) {
                            best_r[b0] = rv0;
                            best_fp[b0] = fp0;
                        }

                        const size_t b1 = static_cast<size_t>( h >> 4 ) & kmask;
                        const double rv1 = rv0 * 4.0;
                        const uint8_t raw1 =
                            static_cast<uint8_t>( ( ( h >> 16 ) ^ 0x5AU ) & 0xFFU );
                        const uint8_t fp1 = ( raw1 == 0 ) ? static_cast<uint8_t>( 2 ) : raw1;
                        if ( rv1 < best_r[b1] ) {
                            best_r[b1] = rv1;
                            best_fp[b1] = fp1;
                        }
                    };

                    if ( include_self ) {
                        const size_t d_self =
                            ( r < col_lim ) ? std::max<size_t>( 1, col_deg[r] ) : 1;
                        consider( r, d_self );
                    }
                    for ( intT k = A.row_ptr[r]; k < A.row_ptr[r + 1]; ++k ) {
                        const size_t c = static_cast<size_t>( A.col_ind[k] );
                        if ( is_hub_col.test( c ) )
                            continue;
                        const size_t dc =
                            ( c < col_lim ) ? std::max<size_t>( 1, col_deg[c] ) : 1;
                        consider( c, dc );
                    }

                    Sketch128& s = out[r];
                    for ( size_t i = 0; i < K_bins; ++i )
                        s.reg[i] = best_fp[i];
                    for ( size_t i = K_bins; i < 16; ++i )
                        s.reg[i] = 0;
                }
            }
        }

        template <typename DataT, typename intT>
        inline size_t count_blocks_perm( const CSR<DataT, intT>& A,
                                         const std::vector<size_t>& row_perm,
                                         const std::vector<uint32_t>& col_perm_inv,
                                         size_t b ) {
            const size_t N = static_cast<size_t>( A.rows );
            const size_t M = static_cast<size_t>( A.cols );
            const size_t nnz = A.col_ind.size();
            if ( N == 0 || M == 0 || nnz == 0 )
                return 0;
            const unsigned log2_b = ilog2nz( b );
            const size_t n_stripes = ( N + b - 1 ) / b;
            const size_t ntiles = ( M + b - 1 ) / b;
            const uint32_t* cpinv = col_perm_inv.data();
            const intT* rptr = A.row_ptr.data();
            const intT* cind = A.col_ind.data();
            const size_t* rp = row_perm.data();
            const int P = active_threads( N, nnz );
            size_t total_blocks = 0;

#pragma omp parallel num_threads( P ) reduction( + : total_blocks )
            {
                std::vector<uint16_t> stamp( ntiles, 0 );
                uint16_t cur = 0;
#pragma omp for schedule( dynamic, 128 )
                for ( size_t s = 0; s < n_stripes; ++s ) {
                    if ( ++cur == 0 ) {
                        std::fill( stamp.begin(), stamp.end(), 0 );
                        cur = 1;
                    }
                    const size_t r_beg = s * b;
                    const size_t r_end = std::min( N, r_beg + b );
                    size_t loc_blk = 0;
                    for ( size_t i = r_beg; i < r_end; ++i ) {
                        const size_t r = rp[i];
                        const intT ks = rptr[r];
                        const intT ke = rptr[r + 1];
                        for ( intT k = ks; k < ke; ++k ) {
                            const uint32_t tid =
                                cpinv[static_cast<size_t>( cind[k] )] >> log2_b;
                            if ( stamp[tid] != cur ) {
                                stamp[tid] = cur;
                                ++loc_blk;
                            }
                        }
                    }
                    total_blocks += loc_blk;
                }
            }
            return total_blocks;
        }

        // Counts blocks for two candidate row/col permutations in a single parallel region
        // reusing the thread-local uint16_t stamp buffer (cuts guard allocation/barrier cost in half).
        template <typename DataT, typename intT>
        inline std::pair<size_t, size_t> count_blocks_perm_pair(
            const CSR<DataT, intT>& A,
            const std::vector<size_t>& rp1,
            const std::vector<uint32_t>& cpinv1,
            const std::vector<size_t>& rp2,
            const std::vector<uint32_t>& cpinv2,
            size_t b ) {
            const size_t N = static_cast<size_t>( A.rows );
            const size_t M = static_cast<size_t>( A.cols );
            const size_t nnz = A.col_ind.size();
            if ( N == 0 || M == 0 || nnz == 0 )
                return { 0, 0 };
            const unsigned log2_b = ilog2nz( b );
            const size_t n_stripes = ( N + b - 1 ) / b;
            const size_t ntiles = ( M + b - 1 ) / b;
            const uint32_t* cp1 = cpinv1.data();
            const uint32_t* cp2 = cpinv2.data();
            const intT* rptr = A.row_ptr.data();
            const intT* cind = A.col_ind.data();
            const size_t* p1 = rp1.data();
            const size_t* p2 = rp2.data();
            const int P = active_threads( N, nnz );
            size_t blk1 = 0, blk2 = 0;

#pragma omp parallel num_threads( P ) reduction( + : blk1, blk2 )
            {
                std::vector<uint16_t> stamp( ntiles, 0 );
                uint16_t cur = 0;
#pragma omp for schedule( dynamic, 64 )
                for ( size_t s = 0; s < n_stripes; ++s ) {
                    if ( ++cur == 0 ) {
                        std::fill( stamp.begin(), stamp.end(), 0 );
                        cur = 1;
                    }
                    const size_t r_beg = s * b;
                    const size_t r_end = std::min( N, r_beg + b );
                    size_t loc = 0;
                    for ( size_t i = r_beg; i < r_end; ++i ) {
                        const size_t r = p1[i];
                        for ( intT k = rptr[r]; k < rptr[r + 1]; ++k ) {
                            const uint32_t tid = cp1[static_cast<size_t>( cind[k] )] >> log2_b;
                            if ( stamp[tid] != cur ) {
                                stamp[tid] = cur;
                                ++loc;
                            }
                        }
                    }
                    blk1 += loc;
                }
#pragma omp for schedule( dynamic, 64 )
                for ( size_t s = 0; s < n_stripes; ++s ) {
                    if ( ++cur == 0 ) {
                        std::fill( stamp.begin(), stamp.end(), 0 );
                        cur = 1;
                    }
                    const size_t r_beg = s * b;
                    const size_t r_end = std::min( N, r_beg + b );
                    size_t loc = 0;
                    for ( size_t i = r_beg; i < r_end; ++i ) {
                        const size_t r = p2[i];
                        for ( intT k = rptr[r]; k < rptr[r + 1]; ++k ) {
                            const uint32_t tid = cp2[static_cast<size_t>( cind[k] )] >> log2_b;
                            if ( stamp[tid] != cur ) {
                                stamp[tid] = cur;
                                ++loc;
                            }
                        }
                    }
                    blk2 += loc;
                }
            }
            return { blk1, blk2 };
        }

        // Exact column-tile packing lower bound B_min(T_C) = sum_t ceil(|e_t| / b).
        template <typename DataT, typename intT>
        inline size_t count_min_tile_blocks( const CSR<DataT, intT>& A,
                                             const std::vector<uint32_t>& col_perm_inv,
                                             size_t b ) {
            const size_t N = static_cast<size_t>( A.rows );
            const size_t M = static_cast<size_t>( A.cols );
            const size_t nnz = A.col_ind.size();
            if ( N == 0 || M == 0 || nnz == 0 )
                return 0;
            const unsigned log2_b = ilog2nz( b );
            const size_t ntiles = ( M + b - 1 ) / b;
            const uint32_t* cpinv = col_perm_inv.data();
            const intT* rptr = A.row_ptr.data();
            const intT* cind = A.col_ind.data();
            std::vector<uint32_t> tile_arity( ntiles, 0 );
            const int P = active_threads( N, nnz );
            const bool use_tls = ( P == 1 || ntiles <= 524288 );

            if ( P == 1 ) {
                std::vector<uint16_t> stamp( ntiles, 0 );
                uint16_t cur = 0;
                for ( size_t r = 0; r < N; ++r ) {
                    if ( ++cur == 0 ) {
                        std::fill( stamp.begin(), stamp.end(), 0 );
                        cur = 1;
                    }
                    for ( intT k = rptr[r]; k < rptr[r + 1]; ++k ) {
                        const uint32_t t = cpinv[static_cast<size_t>( cind[k] )] >> log2_b;
                        if ( stamp[t] != cur ) {
                            stamp[t] = cur;
                            ++tile_arity[t];
                        }
                    }
                }
            } else if ( use_tls ) {
                std::vector<std::vector<uint32_t>> tls( static_cast<size_t>( P ) );
#pragma omp parallel num_threads( P )
                {
                    const int tid = omp_get_thread_num();
                    size_t rs, re;
                    equal_nnz_range( A.row_ptr, N, nnz, tid, P, rs, re );
                    auto& loc = tls[static_cast<size_t>( tid )];
                    loc.assign( ntiles, 0 );
                    std::vector<uint16_t> stamp( ntiles, 0 );
                    uint16_t cur = 0;
                    for ( size_t r = rs; r < re; ++r ) {
                        if ( ++cur == 0 ) {
                            std::fill( stamp.begin(), stamp.end(), 0 );
                            cur = 1;
                        }
                        for ( intT k = rptr[r]; k < rptr[r + 1]; ++k ) {
                            const uint32_t t = cpinv[static_cast<size_t>( cind[k] )] >> log2_b;
                            if ( stamp[t] != cur ) {
                                stamp[t] = cur;
                                ++loc[t];
                            }
                        }
                    }
                }
#pragma omp parallel for schedule( static ) num_threads( P )
                for ( size_t t = 0; t < ntiles; ++t ) {
                    uint32_t sum = 0;
                    for ( int p = 0; p < P; ++p )
                        sum += tls[static_cast<size_t>( p )][t];
                    tile_arity[t] = sum;
                }
            } else {
#pragma omp parallel num_threads( P )
                {
                    const int tid = omp_get_thread_num();
                    size_t rs, re;
                    equal_nnz_range( A.row_ptr, N, nnz, tid, P, rs, re );
                    Coalesce64 cache;
                    std::vector<uint16_t> stamp( ntiles, 0 );
                    uint16_t cur = 0;
                    for ( size_t r = rs; r < re; ++r ) {
                        if ( ++cur == 0 ) {
                            std::fill( stamp.begin(), stamp.end(), 0 );
                            cur = 1;
                        }
                        for ( intT k = rptr[r]; k < rptr[r + 1]; ++k ) {
                            const uint32_t t = cpinv[static_cast<size_t>( cind[k] )] >> log2_b;
                            if ( stamp[t] != cur ) {
                                stamp[t] = cur;
                                cache.bump( t, tile_arity );
                            }
                        }
                    }
                    cache.flush_into( tile_arity );
                }
            }

            size_t min_blocks = 0;
#pragma omp parallel for reduction( + : min_blocks ) schedule( static ) num_threads( P )
            for ( size_t t = 0; t < ntiles; ++t ) {
                min_blocks += ( static_cast<size_t>( tile_arity[t] ) + b - 1 ) / b;
            }
            return min_blocks;
        }

        // ====================================================================
        // UNIFIED FRACTIONAL-DEGREE BOTTOM-K PRIORITY SKETCH (S_K)
        // ====================================================================
        // Packs (prio_bits, id) into a single comparable uint64_t key with
        // sentinel padding (UINT64_MAX) and a 128-bit exact bloom mask for
        // 2-cycle zero-false-negative disjoint rejection.
        inline uint64_t pack_prio_key( float prio, uint32_t id ) noexcept {
            return ( static_cast<uint64_t>( std::bit_cast<uint32_t>( prio ) ) << 32 ) |
                   static_cast<uint64_t>( id );
        }

        inline float unpack_key_prio( uint64_t k ) noexcept {
            return std::bit_cast<float>( static_cast<uint32_t>( k >> 32 ) );
        }

        inline uint64_t bloom64_bit( uint32_t id ) noexcept {
            return 1ULL << ( ( id * 0x9e3779b1U ) >> 26 );
        }

        template <size_t K_CAP = 16>
        struct BottomKSketch {
            static constexpr size_t MAX_K = K_CAP;
            uint64_t key[K_CAP];
            float alpha[K_CAP];
            uint64_t bloom = 0;
            float tau = std::numeric_limits<float>::infinity();
            float inv_tau = 0.0f; // cached 1/tau (0 when tau == inf)
            uint8_t len = 0;

            inline void clear() noexcept {
                tau = std::numeric_limits<float>::infinity();
                inv_tau = 0.0f;
                bloom = 0;
                len = 0;
            }

            inline void refresh_inv_tau() noexcept {
                inv_tau = std::isinf( tau ) ? 0.0f : ( 1.0f / tau );
            }

            inline void finalize( size_t ) noexcept {
                uint64_t bm = 0;
                for ( size_t i = 0; i < len; ++i )
                    bm |= bloom64_bit( static_cast<uint32_t>( key[i] ) );
                bloom = bm;
                refresh_inv_tau();
            }

            // Maintains sorted top-K smallest (prio, id) packed keys and exact (K+1)-th
            // priority tau with zero float divisions during insertion.
            // Duplicate-safe (`CHECK_DUP = true`) allows omitting per-thread stamp arrays
            // in build_tile_bottomk_sketches with 100% bit-identical output.
            template <bool CHECK_DUP = false>
            inline void insert( uint32_t elem_id,
                                float elem_prio,
                                float elem_alpha,
                                size_t K ) noexcept {
                if ( K == 0 ) {
                    tau = std::min( tau, elem_prio );
                    return;
                }
                const uint64_t ek = pack_prio_key( elem_prio, elem_id );
                const size_t n = len;
                if constexpr ( CHECK_DUP ) {
                    for ( size_t i = 0; i < n; ++i ) {
                        if ( key[i] == ek )
                            return;
                    }
                }
                if ( n < K ) {
                    size_t pos = n;
                    while ( pos > 0 && ek < key[pos - 1] ) {
                        key[pos] = key[pos - 1];
                        alpha[pos] = alpha[pos - 1];
                        --pos;
                    }
                    key[pos] = ek;
                    alpha[pos] = elem_alpha;
                    len = static_cast<uint8_t>( n + 1 );
                } else {
                    if ( ek < key[K - 1] ) {
                        tau = std::min( tau, unpack_key_prio( key[K - 1] ) );
                        size_t pos = K - 1;
                        while ( pos > 0 && ek < key[pos - 1] ) {
                            key[pos] = key[pos - 1];
                            alpha[pos] = alpha[pos - 1];
                            --pos;
                        }
                        key[pos] = ek;
                        alpha[pos] = elem_alpha;
                    } else {
                        tau = std::min( tau, elem_prio );
                    }
                }
            }
        };

        template <typename Fn>
        inline decltype( auto ) dispatch_k_cap( size_t K, Fn&& fn ) {
            if ( K <= 4 )
                return fn( std::integral_constant<size_t, 4>{} );
            if ( K <= 8 )
                return fn( std::integral_constant<size_t, 8>{} );
            if ( K <= 16 )
                return fn( std::integral_constant<size_t, 16>{} );
            return fn( std::integral_constant<size_t, 32>{} );
        }

        // Exact O(K) sketch union Merge_K: returns (S_K(A u B), tau_{A u B}).
        template <size_t K_CAP>
        inline BottomKSketch<K_CAP> merge_bottomk( const BottomKSketch<K_CAP>& a,
                                                   const BottomKSketch<K_CAP>& b,
                                                   size_t K ) noexcept {
            BottomKSketch<K_CAP> out;
            out.tau = std::min( a.tau, b.tau );
            size_t ia = 0, ib = 0, out_n = 0;
            const size_t na = a.len, nb = b.len;
            uint64_t bm = 0;
            constexpr uint64_t SENT = std::numeric_limits<uint64_t>::max();

            while ( out_n < K && ( ia < na || ib < nb ) ) {
                const uint64_t ka = ( ia < na ) ? a.key[ia] : SENT;
                const uint64_t kb = ( ib < nb ) ? b.key[ib] : SENT;
                const bool take_a = ( ka <= kb );
                const bool take_b = ( kb <= ka );
                const uint64_t chosen = take_a ? ka : kb;
                out.key[out_n] = chosen;
                out.alpha[out_n] = take_a ? a.alpha[ia] : b.alpha[ib];
                bm |= bloom64_bit( static_cast<uint32_t>( chosen ) );
                ia += static_cast<size_t>( take_a );
                ib += static_cast<size_t>( take_b );
                ++out_n;
            }
            if ( ia < na )
                out.tau = std::min( out.tau, unpack_key_prio( a.key[ia] ) );
            if ( ib < nb )
                out.tau = std::min( out.tau, unpack_key_prio( b.key[ib] ) );
            out.len = static_cast<uint8_t>( out_n );
            out.bloom = bm;
            if ( out.tau == a.tau )
                out.inv_tau = a.inv_tau;
            else if ( out.tau == b.tau )
                out.inv_tau = b.inv_tau;
            else
                out.refresh_inv_tau();
            return out;
        }

        // Exact O(K) Priority-Adjusted Estimator: returns {W_hat(I), W_hat(U)}
        // using alpha_hat(e) = max(alpha(e), 1 / tau_U).
        // Uses 64-bit exact bloom fast-reject + compact packed-key branchless merge.
        template <size_t K_CAP>
        inline std::pair<float, float> bottomk_overlap( const BottomKSketch<K_CAP>& a,
                                                        const BottomKSketch<K_CAP>& b,
                                                        size_t K ) noexcept {
            if ( ( a.bloom & b.bloom ) == 0ULL )
                return { 0.0f, 1.0f };

            float u_alpha[K_CAP];
            uint32_t both_mask = 0;
            size_t ia = 0, ib = 0, nu = 0;
            const size_t na = a.len, nb = b.len;
            constexpr uint64_t SENT = std::numeric_limits<uint64_t>::max();

            while ( nu < K && ( ia < na || ib < nb ) ) {
                const uint64_t ka = ( ia < na ) ? a.key[ia] : SENT;
                const uint64_t kb = ( ib < nb ) ? b.key[ib] : SENT;
                const bool eq = ( ka == kb );
                const bool take_a = ( ka <= kb );
                const bool take_b = ( kb <= ka );
                u_alpha[nu] = take_a ? a.alpha[ia] : b.alpha[ib];
                if ( eq )
                    both_mask |= ( 1U << nu );
                ia += static_cast<size_t>( take_a );
                ib += static_cast<size_t>( take_b );
                ++nu;
            }

            if ( both_mask == 0U )
                return { 0.0f, 1.0f };

            float tau_u = std::min( a.tau, b.tau );
            if ( ia < na )
                tau_u = std::min( tau_u, unpack_key_prio( a.key[ia] ) );
            if ( ib < nb )
                tau_u = std::min( tau_u, unpack_key_prio( b.key[ib] ) );

            float inv_tau;
            if ( tau_u == a.tau )
                inv_tau = a.inv_tau;
            else if ( tau_u == b.tau )
                inv_tau = b.inv_tau;
            else
                inv_tau = std::isinf( tau_u ) ? 0.0f : ( 1.0f / tau_u );

            float W_I = 0.0f, W_U = 0.0f;
            for ( size_t t = 0; t < nu; ++t ) {
                const float w_hat = std::max( u_alpha[t], inv_tau );
                W_U += w_hat;
                if ( ( both_mask >> t ) & 1U )
                    W_I += w_hat;
            }
            return { W_I, W_U };
        }

        // Exact O(K) Jaccard affinity oracle: J_hat_K(a, b) = W_hat(I) / W_hat(U) in [0, 1].
        template <size_t K_CAP>
        inline float bottomk_jaccard( const BottomKSketch<K_CAP>& a,
                                      const BottomKSketch<K_CAP>& b,
                                      size_t K ) noexcept {
            const auto [W_I, W_U] = bottomk_overlap( a, b, K );
            return ( W_U > 0.0f ) ? ( W_I / W_U ) : 0.0f;
        }

        // Computes tile arities |e_t| over non-hub columns in O(nnz) time using
        // thread-local stamp deduplication and lock-free TLS counters when ntiles <= 262144
        // (falling back to Coalesce64 on very wide matrices).
        template <typename DataT, typename intT>
        inline void compute_tile_arities( const CSR<DataT, intT>& A,
                                          const Bitset& is_hub_col,
                                          const std::vector<uint32_t>& col_perm_inv,
                                          unsigned log2_b,
                                          size_t ntiles,
                                          std::vector<uint32_t>& tile_arity ) {
            const size_t N = static_cast<size_t>( A.rows );
            const size_t nnz = A.col_ind.size();
            tile_arity.assign( ntiles, 0 );
            if ( N == 0 || ntiles == 0 || nnz == 0 )
                return;

            const uint32_t* cpinv = col_perm_inv.data();
            const int P = active_threads( N, nnz );
            const bool use_tls = ( ntiles <= 262144 );
            std::vector<std::vector<uint32_t>> tls_arity;
            if ( use_tls )
                tls_arity.resize( static_cast<size_t>( P ) );

#pragma omp parallel num_threads( P )
            {
                const int tid = omp_get_thread_num();
                size_t rs, re;
                equal_nnz_range( A.row_ptr, N, nnz, tid, P, rs, re );
                std::vector<uint32_t> stamp( ntiles, 0 );
                uint32_t cur = 0;

                if ( use_tls ) {
                    auto& loc = tls_arity[static_cast<size_t>( tid )];
                    loc.assign( ntiles, 0 );
                    for ( size_t r = rs; r < re; ++r ) {
                        if ( ++cur == 0 ) {
                            std::fill( stamp.begin(), stamp.end(), 0 );
                            cur = 1;
                        }
                        for ( intT k = A.row_ptr[r]; k < A.row_ptr[r + 1]; ++k ) {
                            const size_t c = static_cast<size_t>( A.col_ind[k] );
                            if ( is_hub_col.test( c ) )
                                continue;
                            const uint32_t t = cpinv[c] >> log2_b;
                            if ( stamp[t] != cur ) {
                                stamp[t] = cur;
                                ++loc[t];
                            }
                        }
                    }
                } else {
                    Coalesce64 cache;
                    for ( size_t r = rs; r < re; ++r ) {
                        if ( ++cur == 0 ) {
                            std::fill( stamp.begin(), stamp.end(), 0 );
                            cur = 1;
                        }
                        for ( intT k = A.row_ptr[r]; k < A.row_ptr[r + 1]; ++k ) {
                            const size_t c = static_cast<size_t>( A.col_ind[k] );
                            if ( is_hub_col.test( c ) )
                                continue;
                            const uint32_t t = cpinv[c] >> log2_b;
                            if ( stamp[t] != cur ) {
                                stamp[t] = cur;
                                cache.bump( t, tile_arity );
                            }
                        }
                    }
                    cache.flush_into( tile_arity );
                }
            }

            if ( use_tls ) {
#pragma omp parallel for schedule( static ) num_threads( P )
                for ( size_t t = 0; t < ntiles; ++t ) {
                    uint32_t sum = 0;
                    for ( int p = 0; p < P; ++p )
                        sum += tls_arity[static_cast<size_t>( p )][t];
                    tile_arity[t] = sum;
                }
            }
        }

        // Column-tile-level Bottom-K sketch builder (alpha(e_t) = 1/|e_t| over E_{core, T_C}):
        // Uses Thorup's strongly 2-universal multiply-shift hash, precomputed col_to_tile
        // (folding hub filtering + shift into 1 array), zero-division priority u * deg,
        // uint16_t L1/L2 stamp deduplication, and register-cached tau rejection.
        template <size_t K_CAP = 16, typename DataT, typename intT>
        inline void build_tile_bottomk_sketches( const CSR<DataT, intT>& A,
                                                 const Bitset& is_hub_col,
                                                 const std::vector<uint32_t>& col_perm_inv,
                                                 unsigned log2_b,
                                                 size_t K,
                                                 uint64_t seed,
                                                 bool fractional_weights,
                                                 std::vector<BottomKSketch<K_CAP>>& out ) {
            const size_t N = static_cast<size_t>( A.rows );
            const size_t M = static_cast<size_t>( A.cols );
            const size_t nnz = A.col_ind.size();
            const size_t b = 1ULL << log2_b;
            const size_t ntiles = ( M + b - 1 ) / b;
            K = std::min<size_t>( K, K_CAP );
            out.resize( N );
            if ( N == 0 || M == 0 )
                return;

            const uint32_t* cpinv = col_perm_inv.data();
            const intT* rptr = A.row_ptr.data();
            const intT* cind = A.col_ind.data();
            const int P = active_threads( N, nnz );
            constexpr uint32_t HUB_SENT = std::numeric_limits<uint32_t>::max();

            // Precompute col_to_tile[c] = HUB_SENT if hub, else (cpinv[c] >> log2_b)
            std::vector<uint32_t> col_to_tile( M );
            uint32_t* c2t = col_to_tile.data();
#pragma omp parallel for schedule( static ) num_threads( P )
            for ( size_t c = 0; c < M; ++c )
                c2t[c] = is_hub_col.test( c ) ? HUB_SENT : ( cpinv[c] >> log2_b );

            std::vector<uint32_t> tile_arity;
            if ( fractional_weights ) {
                tile_arity.assign( ntiles, 0 );
                const bool use_tls = ( P == 1 || ntiles <= 524288 );
                if ( P == 1 ) {
                    std::vector<uint16_t> stamp( ntiles, 0 );
                    uint16_t cur = 0;
                    for ( size_t r = 0; r < N; ++r ) {
                        if ( ++cur == 0 ) {
                            std::fill( stamp.begin(), stamp.end(), 0 );
                            cur = 1;
                        }
                        for ( intT k = rptr[r]; k < rptr[r + 1]; ++k ) {
                            const uint32_t t = c2t[static_cast<size_t>( cind[k] )];
                            if ( t == HUB_SENT )
                                continue;
                            if ( stamp[t] != cur ) {
                                stamp[t] = cur;
                                ++tile_arity[t];
                            }
                        }
                    }
                } else if ( use_tls ) {
                    std::vector<std::vector<uint32_t>> tls( static_cast<size_t>( P ) );
#pragma omp parallel num_threads( P )
                    {
                        const int tid = omp_get_thread_num();
                        size_t rs, re;
                        equal_nnz_range( A.row_ptr, N, nnz, tid, P, rs, re );
                        auto& loc = tls[static_cast<size_t>( tid )];
                        loc.assign( ntiles, 0 );
                        std::vector<uint16_t> stamp( ntiles, 0 );
                        uint16_t cur = 0;
                        for ( size_t r = rs; r < re; ++r ) {
                            if ( ++cur == 0 ) {
                                std::fill( stamp.begin(), stamp.end(), 0 );
                                cur = 1;
                            }
                            for ( intT k = rptr[r]; k < rptr[r + 1]; ++k ) {
                                const uint32_t t = c2t[static_cast<size_t>( cind[k] )];
                                if ( t == HUB_SENT )
                                    continue;
                                if ( stamp[t] != cur ) {
                                    stamp[t] = cur;
                                    ++loc[t];
                                }
                            }
                        }
                    }
#pragma omp parallel for schedule( static ) num_threads( P )
                    for ( size_t t = 0; t < ntiles; ++t ) {
                        uint32_t sum = 0;
                        for ( int p = 0; p < P; ++p )
                            sum += tls[static_cast<size_t>( p )][t];
                        tile_arity[t] = sum;
                    }
                } else {
                    compute_tile_arities( A, is_hub_col, col_perm_inv, log2_b, ntiles, tile_arity );
                }
            }

            std::vector<float> tile_prio( ntiles );
            std::vector<float> tile_alpha( ntiles );
            const ThorupMultShift24 hasher( seed );
#pragma omp parallel for schedule( static ) num_threads( P )
            for ( size_t t = 0; t < ntiles; ++t ) {
                const float u = hasher.uniform_pos( static_cast<uint32_t>( t ) );
                if ( fractional_weights ) {
                    const float deg_f =
                        static_cast<float>( std::max<uint32_t>( 1U, tile_arity[t] ) );
                    tile_alpha[t] = 1.0f / deg_f;
                    tile_prio[t] = u * deg_f;
                } else {
                    tile_alpha[t] = 1.0f;
                    tile_prio[t] = u;
                }
            }

            const float* t_prio = tile_prio.data();
            const float* t_alpha = tile_alpha.data();

#pragma omp parallel num_threads( P )
            {
                const int tid = omp_get_thread_num();
                size_t rs, re;
                equal_nnz_range( A.row_ptr, N, nnz, tid, P, rs, re );

                std::vector<uint16_t> local_stamp( ntiles, 0 );
                uint16_t cur = 0;
                uint16_t* lst = local_stamp.data();

                for ( size_t r = rs; r < re; ++r ) {
                    BottomKSketch<K_CAP>& sk = out[r];
                    sk.clear();

                    if ( ++cur == 0 ) {
                        std::fill( local_stamp.begin(), local_stamp.end(), 0 );
                        cur = 1;
                    }

                    const intT ks = rptr[r];
                    const intT ke = rptr[r + 1];
                    float cur_tau = std::numeric_limits<float>::infinity();

                    for ( intT k = ks; k < ke; ++k ) {
                        const uint32_t t = c2t[static_cast<size_t>( cind[k] )];
                        if ( t == HUB_SENT || lst[t] == cur )
                            continue;
                        lst[t] = cur;

                        const float pr = t_prio[t];
                        if ( pr >= cur_tau )
                            continue;
                        sk.insert( t, pr, t_alpha[t], K );
                        if ( sk.len == K )
                            cur_tau = sk.tau;
                    }
                    // Fallback for hub-only leaf rows (e.g., star-graph leaves in email-EuAll)
                    if ( sk.len == 0 && ks < ke ) {
                        for ( intT k = ks; k < ke; ++k ) {
                            const size_t c = static_cast<size_t>( cind[k] );
                            const uint32_t t = cpinv[c] >> log2_b;
                            if ( lst[t] == cur )
                                continue;
                            lst[t] = cur;
                            const float pr = t_prio[t];
                            if ( pr >= cur_tau )
                                continue;
                            sk.insert( t, pr, t_alpha[t], K );
                            if ( sk.len == K )
                                cur_tau = sk.tau;
                        }
                    }
                    sk.finalize( K );
                }
            }
        }

        // Column-level Bottom-K sketch builder (alpha(e_c) = 1/|e_c| over E_core):
        // Uses Thorup's strongly 2-universal multiply-shift hash, folds hub filtering
        // directly into col_prio[c] = +inf (1 load + 1 compare on the fast path!),
        // and eliminates per-thread local_stamp[M] on duplicate-free sorted CSR rows.
        template <size_t K_CAP = 16, typename DataT, typename intT>
        inline void build_col_bottomk_sketches( const CSR<DataT, intT>& A,
                                                const Bitset& is_hub_col,
                                                const std::vector<size_t>& col_deg,
                                                uint64_t seed,
                                                bool include_self,
                                                size_t K,
                                                bool fractional_weights,
                                                std::vector<BottomKSketch<K_CAP>>& out ) {
            const size_t N = static_cast<size_t>( A.rows );
            const size_t M = static_cast<size_t>( A.cols );
            const size_t nnz = A.col_ind.size();
            const size_t col_lim = col_deg.size();
            K = std::min<size_t>( K, K_CAP );
            out.resize( N );
            if ( N == 0 || M == 0 )
                return;

            std::vector<float> col_prio( M ), col_alpha( M );
            const ThorupMultShift24 hasher( seed );
            const int P = active_threads( N, nnz );
            constexpr float INF = std::numeric_limits<float>::infinity();
#pragma omp parallel for schedule( static ) num_threads( P )
            for ( size_t c = 0; c < M; ++c ) {
                if ( is_hub_col.test( c ) ) {
                    col_prio[c] = INF;
                    col_alpha[c] = 0.0f;
                    continue;
                }
                const float u = hasher.uniform_pos( static_cast<uint32_t>( c ) );
                if ( fractional_weights ) {
                    const size_t deg = ( c < col_lim ) ? col_deg[c] : 0;
                    const float deg_f = static_cast<float>( std::max<size_t>( 1, deg ) );
                    col_alpha[c] = 1.0f / deg_f;
                    col_prio[c] = u * deg_f;
                } else {
                    col_alpha[c] = 1.0f;
                    col_prio[c] = u;
                }
            }

            const float* c_prio = col_prio.data();
            const float* c_alpha = col_alpha.data();
            const intT* rptr = A.row_ptr.data();
            const intT* cind = A.col_ind.data();

#pragma omp parallel num_threads( P )
            {
                const int tid = omp_get_thread_num();
                size_t rs, re;
                equal_nnz_range( A.row_ptr, N, nnz, tid, P, rs, re );

                for ( size_t r = rs; r < re; ++r ) {
                    BottomKSketch<K_CAP>& sk = out[r];
                    sk.clear();

                    const intT ks = rptr[r];
                    const intT ke = rptr[r + 1];
                    float cur_tau = INF;

                    if ( include_self && r < M ) {
                        const float pr_self = c_prio[r];
                        if ( pr_self < INF ) {
                            sk.insert( static_cast<uint32_t>( r ), pr_self, c_alpha[r], K );
                            if ( sk.len == K )
                                cur_tau = sk.tau;
                        }
                    }

                    // Zero-stamp, duplicate-safe fast-reject scan:
                    // Works identically on both sorted and unsorted CSR rows!
                    for ( intT k = ks; k < ke; ++k ) {
                        const uint32_t c = static_cast<uint32_t>( cind[k] );
                        const float pr = c_prio[c];
                        if ( pr >= cur_tau )
                            continue;
                        sk.template insert<true>( c, pr, c_alpha[c], K );
                        if ( sk.len == K )
                            cur_tau = sk.tau;
                    }
                    sk.finalize( K );
                }
            }
        }

        // Builds deduplicated per-row column-tile ID lists over non-hub columns in O(nnz)
        // using thread-local stamp deduplication (used by ExactSPABestFit reference packer).
        template <typename DataT, typename intT>
        inline void build_row_tiles( const CSR<DataT, intT>& A,
                                     const Bitset& is_hub_col,
                                     const std::vector<uint32_t>& col_perm_inv,
                                     unsigned log2_b,
                                     std::vector<std::vector<uint32_t>>& row_tiles ) {
            const size_t N = static_cast<size_t>( A.rows );
            const size_t M = static_cast<size_t>( A.cols );
            const size_t nnz = A.col_ind.size();
            const size_t b = 1ULL << log2_b;
            const size_t ntiles = ( M + b - 1 ) / b;
            const uint32_t* cpinv = col_perm_inv.data();
            const int P = active_threads( N, nnz );
            row_tiles.assign( N, {} );
            if ( N == 0 || M == 0 )
                return;

#pragma omp parallel num_threads( P )
            {
                const int tid = omp_get_thread_num();
                size_t rs, re;
                equal_nnz_range( A.row_ptr, N, nnz, tid, P, rs, re );
                std::vector<uint32_t> stamp( ntiles, 0 );
                uint32_t cur = 0;

                for ( size_t r = rs; r < re; ++r ) {
                    if ( ++cur == 0 ) {
                        std::fill( stamp.begin(), stamp.end(), 0 );
                        cur = 1;
                    }
                    auto& tids = row_tiles[r];
                    tids.reserve( static_cast<size_t>( A.row_ptr[r + 1] - A.row_ptr[r] ) );
                    for ( intT k = A.row_ptr[r]; k < A.row_ptr[r + 1]; ++k ) {
                        const size_t c = static_cast<size_t>( A.col_ind[k] );
                        if ( is_hub_col.test( c ) )
                            continue;
                        const uint32_t t = cpinv[c] >> log2_b;
                        if ( stamp[t] != cur ) {
                            stamp[t] = cur;
                            tids.push_back( t );
                        }
                    }
                }
            }
        }

        // Algorithm 1: Size-Scaled Best-Fit Multi-Stripe Packing via Mergeable Bottom-K Sketches.
        // Maintains up to `M_open` concurrent partial stripes per parallel chunk, scoring
        // each incoming row in O(M_open * K) time and opening a new stripe when
        // J_hat_K < open_theta / (|R| + 1).
        template <size_t K_CAP, typename DataT, typename intT>
        inline void best_fit_bottomk_pack_impl( const CSR<DataT, intT>& A,
                                                const Bitset& is_hub_col,
                                                const std::vector<uint32_t>& col_perm_inv,
                                                unsigned log2_b,
                                                const std::vector<size_t>& wave_perm,
                                                size_t b,
                                                size_t K,
                                                size_t M_open,
                                                double open_theta,
                                                uint64_t seed,
                                                bool fractional_weights,
                                                bool score_by_jaccard,
                                                std::vector<size_t>& row_perm ) {
            const size_t N = wave_perm.size();
            row_perm.resize( N );
            if ( N == 0 )
                return;
            if ( b <= 1 ) {
                row_perm = wave_perm;
                return;
            }

            K = std::min<size_t>( K, K_CAP );
            M_open = std::clamp<size_t>( M_open, 1, 64 );

            std::vector<BottomKSketch<K_CAP>> row_sk;
            build_tile_bottomk_sketches<K_CAP>(
                A, is_hub_col, col_perm_inv, log2_b, K, seed, fractional_weights, row_sk );

            const size_t chunk_stripes = std::max<size_t>( 64, M_open * 8 );
            const size_t chunk_rows = chunk_stripes * b;
            const size_t n_chunks = ( N + chunk_rows - 1 ) / chunk_rows;
            const int P = active_threads( N, A.col_ind.size() );
            const float theta = static_cast<float>( open_theta );
            float th_tbl[18];
            for ( size_t s = 0; s < 18; ++s )
                th_tbl[s] = theta / static_cast<float>( s + 1 );

#pragma omp parallel num_threads( P )
            {
                struct OpenStripe {
                    BottomKSketch<K_CAP> sk;
                    uint32_t rows[16];
                    uint8_t sz = 0;
                };
                std::vector<OpenStripe> pool( M_open );

#pragma omp for schedule( dynamic, 1 )
                for ( size_t ch = 0; ch < n_chunks; ++ch ) {
                    const size_t base = ch * chunk_rows;
                    const size_t lim = std::min( N, base + chunk_rows );
                    size_t out_pos = base;
                    size_t n_open = 0;
                    int last_j = -1;

                    for ( size_t i = base; i < lim; ++i ) {
                        const uint32_t r = static_cast<uint32_t>( wave_perm[i] );
                        const BottomKSketch<K_CAP>& rsk = row_sk[r];

                        size_t best_j = M_open;
                        float best_score = -1.0f;
                        float best_jac = -1.0f;

                        auto consider = [&]( size_t j ) noexcept {
                            const auto [W_I, W_U] = bottomk_overlap( pool[j].sk, rsk, K );
                            const float jac = ( W_U > 0.0f ) ? ( W_I / W_U ) : 0.0f;
                            const float sc = score_by_jaccard ? jac : W_I;
                            if ( sc > best_score ) {
                                best_score = sc;
                                best_jac = jac;
                                best_j = j;
                            }
                        };

                        bool fast = false;
                        if ( score_by_jaccard && last_j >= 0 &&
                             static_cast<size_t>( last_j ) < n_open ) {
                            consider( static_cast<size_t>( last_j ) );
                            fast = ( best_j == static_cast<size_t>( last_j ) &&
                                     best_jac >= 0.6f );
                        }

                        if ( !fast ) {
                            const int skip_j =
                                ( score_by_jaccard && last_j >= 0 &&
                                  static_cast<size_t>( last_j ) < n_open )
                                    ? last_j
                                    : -1;
                            for ( size_t j = 0; j < n_open; ++j ) {
                                if ( static_cast<int>( j ) == skip_j )
                                    continue;
                                consider( j );
                            }
                        }

                        // Occupancy-scaled open threshold (Algorithm 1):
                        // stripe holding |R| rows accepts J_hat >= theta / (|R| + 1).
                        // When score_by_jaccard is false (RawWI ablation), gate on raw
                        // score without denominator normalization W_U.
                        const float min_th =
                            ( best_j < n_open ) ? th_tbl[pool[best_j].sz] : 1.0f;
                        const float gate_val = score_by_jaccard ? best_jac : best_score;
                        if ( n_open < M_open &&
                             ( best_j == M_open || gate_val < min_th ) ) {
                            const size_t new_j = n_open++;
                            OpenStripe& st = pool[new_j];
                            st.sk = rsk;
                            st.rows[0] = r;
                            st.sz = 1;
                            last_j = static_cast<int>( new_j );
                            continue;
                        }

                        OpenStripe& st = pool[best_j];
                        st.rows[st.sz++] = r;
                        if ( st.sz == b ) {
                            for ( size_t t = 0; t < b; ++t )
                                row_perm[out_pos++] = st.rows[t];
                            if ( best_j + 1 < n_open )
                                pool[best_j] = pool[n_open - 1];
                            --n_open;
                            last_j = -1;
                        } else {
                            st.sk = merge_bottomk( st.sk, rsk, K );
                            last_j = static_cast<int>( best_j );
                        }
                    }

                    for ( size_t j = 0; j < n_open; ++j ) {
                        for ( uint8_t t = 0; t < pool[j].sz; ++t )
                            row_perm[out_pos++] = pool[j].rows[t];
                    }
                }
            }
        }

        template <typename DataT, typename intT>
        inline void best_fit_bottomk_pack( const CSR<DataT, intT>& A,
                                           const Bitset& is_hub_col,
                                           const std::vector<uint32_t>& col_perm_inv,
                                           unsigned log2_b,
                                           const std::vector<size_t>& wave_perm,
                                           size_t b,
                                           size_t K,
                                           size_t M_open,
                                           double open_theta,
                                           uint64_t seed,
                                           bool fractional_weights,
                                           bool score_by_jaccard,
                                           std::vector<size_t>& row_perm ) {
            dispatch_k_cap( K, [&]( auto k_cap_tag ) {
                constexpr size_t K_CAP = decltype( k_cap_tag )::value;
                best_fit_bottomk_pack_impl<K_CAP>( A,
                                                   is_hub_col,
                                                   col_perm_inv,
                                                   log2_b,
                                                   wave_perm,
                                                   b,
                                                   K,
                                                   M_open,
                                                   open_theta,
                                                   seed,
                                                   fractional_weights,
                                                   score_by_jaccard,
                                                   row_perm );
            } );
        }

        // Fast parallel intra-partition local BFS wavefront (for symmetric square matrices):
        // Reorders vertices strictly inside each contiguous partition [l_j, r_j) so both
        // rows AND columns inside every leaf become tile-coherent BEFORE BottomKBestFit packing.
        // Preserves p(r) = floor(r * K / N) 100% identically -> 0% impact on KM1/EdgeCut/Imb!
        template <typename DataT, typename intT>
        inline void local_intra_partition_wavefront( const CSR<DataT, intT>& A,
                                                     const Bitset& is_hub,
                                                     size_t n_parts,
                                                     size_t b,
                                                     std::vector<size_t>& perm ) {
            const size_t N = perm.size();
            if ( N == 0 || A.rows != A.cols || n_parts == 0 )
                return;
            const size_t K_parts = std::min<size_t>( n_parts, N );
            if ( N / K_parts < 2 * b )
                return;

            const int P = active_threads( N, A.col_ind.size() );
            auto part_start = [N, K_parts]( size_t j ) noexcept -> size_t {
                return static_cast<size_t>(
                    ( static_cast<__uint128_t>( j ) * N + ( K_parts - 1 ) ) / K_parts );
            };

            std::vector<uint32_t> v_part( N );
#pragma omp parallel for schedule( static ) num_threads( P )
            for ( size_t j = 0; j < K_parts; ++j ) {
                const size_t l = part_start( j );
                const size_t r = part_start( j + 1 );
                for ( size_t i = l; i < r; ++i )
                    v_part[perm[i]] = static_cast<uint32_t>( j );
            }

            std::vector<uint8_t> vis( N, 0 );
            const intT* rptr = A.row_ptr.data();
            const intT* cind = A.col_ind.data();

#pragma omp parallel num_threads( P )
            {
                std::vector<uint32_t> verts;
                std::vector<uint32_t> q;
                std::vector<uint32_t> nbrs;
                std::vector<uint32_t> out;

#pragma omp for schedule( dynamic, 1 )
                for ( size_t j = 0; j < K_parts; ++j ) {
                    const size_t l = part_start( j );
                    const size_t r = part_start( j + 1 );
                    const size_t len = r - l;
                    if ( len < 2 * b )
                        continue;

                    verts.resize( len );
                    for ( size_t i = 0; i < len; ++i )
                        verts[i] = static_cast<uint32_t>( perm[l + i] );

                    // Sort seeds by ascending degree so BFS starts at peripheral low-degree nodes
                    std::sort( verts.begin(), verts.end(), [&]( uint32_t a, uint32_t c ) {
                        const intT da = rptr[a + 1] - rptr[a];
                        const intT dc = rptr[c + 1] - rptr[c];
                        return ( da != dc ) ? ( da < dc ) : ( a < c );
                    } );

                    out.clear();
                    out.reserve( len );
                    q.clear();
                    const uint32_t jp = static_cast<uint32_t>( j );

                    for ( uint32_t seed_u : verts ) {
                        if ( vis[seed_u] )
                            continue;
                        const size_t comp_beg = out.size();
                        vis[seed_u] = 1;
                        q.clear();
                        q.push_back( seed_u );
                        size_t qh = 0;
                        while ( qh < q.size() ) {
                            const uint32_t u = q[qh++];
                            out.push_back( u );
                            if ( is_hub.test( u ) )
                                continue;
                            nbrs.clear();
                            for ( intT k = rptr[u]; k < rptr[u + 1]; ++k ) {
                                const uint32_t v = static_cast<uint32_t>( cind[k] );
                                if ( v < N && v_part[v] == jp && !vis[v] && !is_hub.test( v ) ) {
                                    vis[v] = 1;
                                    nbrs.push_back( v );
                                }
                            }
                            if ( nbrs.size() > 1 ) {
                                std::sort( nbrs.begin(), nbrs.end(), [&]( uint32_t a, uint32_t c ) {
                                    return ( rptr[a + 1] - rptr[a] ) < ( rptr[c + 1] - rptr[c] );
                                } );
                            }
                            for ( uint32_t v : nbrs )
                                q.push_back( v );
                        }
                        // Reverse Cuthill-McKee ordering within component
                        std::reverse( out.begin() + static_cast<ptrdiff_t>( comp_beg ), out.end() );
                    }

                    for ( size_t i = 0; i < len; ++i )
                        perm[l + i] = out[i];
                }
            }
        }

        // Intra-Partition Leaf Packing for HALO-Part:
        // Runs BottomKBestFit strictly within each contiguous k-way leaf partition
        // [ceil(j * N / n_parts), ceil((j + 1) * N / n_parts)), keeping every row's
        // partition membership p(r) = floor(r * n_parts / N) 100% invariant (exact same
        // KM1, net_cut, edge_cut_ratio, imbalance_rows, imbalance_nnz) while restoring
        // hardware-aligned b x b tile density inside each leaf.
        template <size_t K_CAP, typename DataT, typename intT>
        inline void best_fit_bottomk_pack_partitioned_impl( const CSR<DataT, intT>& A,
                                                            const Bitset& is_hub_col,
                                                            const std::vector<uint32_t>& col_perm_inv,
                                                            unsigned log2_b,
                                                            const std::vector<size_t>& part_perm,
                                                            size_t n_parts,
                                                            size_t b,
                                                            size_t K,
                                                            size_t M_open,
                                                            double open_theta,
                                                            uint64_t seed,
                                                            bool fractional_weights,
                                                            bool score_by_jaccard,
                                                            std::vector<size_t>& out_perm ) {
            const size_t N = part_perm.size();
            out_perm.resize( N );
            if ( N == 0 )
                return;
            if ( b <= 1 || n_parts == 0 ) {
                out_perm = part_perm;
                return;
            }
            const size_t K_parts = std::min<size_t>( n_parts, N );

            K = std::min<size_t>( K, K_CAP );
            M_open = std::clamp<size_t>( M_open, 1, 64 );

            const size_t chunk_stripes = std::max<size_t>( 64, M_open * 8 );
            const size_t chunk_rows = chunk_stripes * b;

            struct PackRange {
                size_t l;
                size_t r;
            };
            std::vector<PackRange> tasks;
            tasks.reserve( K_parts );

            auto part_start = [N, K_parts]( size_t j ) noexcept -> size_t {
                return static_cast<size_t>(
                    ( static_cast<__uint128_t>( j ) * N + ( K_parts - 1 ) ) / K_parts );
            };

            bool any_copy = false;
            for ( size_t j = 0; j < K_parts; ++j ) {
                const size_t l = part_start( j );
                const size_t r = part_start( j + 1 );
                const size_t len = r - l;
                if ( len < 2 * b ) {
                    for ( size_t i = l; i < r; ++i )
                        out_perm[i] = part_perm[i];
                    any_copy = true;
                } else if ( len <= chunk_rows ) {
                    tasks.push_back( PackRange{ l, r } );
                } else {
                    const size_t l_aligned = ( ( l + b - 1 ) / b ) * b;
                    size_t pos = l;
                    size_t next_end = std::min( r, l_aligned + chunk_rows );
                    while ( pos < r ) {
                        if ( r - next_end < 2 * b )
                            next_end = r;
                        tasks.push_back( PackRange{ pos, next_end } );
                        pos = next_end;
                        next_end = std::min( r, pos + chunk_rows );
                    }
                }
            }
            (void)any_copy;

            if ( tasks.empty() )
                return;

            std::vector<BottomKSketch<K_CAP>> row_sk;
            build_tile_bottomk_sketches<K_CAP>(
                A, is_hub_col, col_perm_inv, log2_b, K, seed, fractional_weights, row_sk );

            const int P = active_threads( N, A.col_ind.size() );
            const float theta = static_cast<float>( open_theta );
            float th_tbl[18];
            for ( size_t s = 0; s < 18; ++s )
                th_tbl[s] = theta / static_cast<float>( s + 1 );

#pragma omp parallel num_threads( P )
            {
                struct OpenStripe {
                    BottomKSketch<K_CAP> sk;
                    uint32_t rows[16];
                    uint8_t sz = 0;
                };
                std::vector<OpenStripe> pool( M_open );

#pragma omp for schedule( dynamic, 1 )
                for ( size_t ti = 0; ti < tasks.size(); ++ti ) {
                    const size_t base = tasks[ti].l;
                    const size_t lim = tasks[ti].r;
                    const size_t aligned_l = ( ( base + b - 1 ) / b ) * b;
                    const size_t aligned_r = ( lim / b ) * b;

                    size_t out_aligned = aligned_l;
                    size_t out_prefix = base;
                    size_t out_suffix = aligned_r;
                    auto emit_unaligned = [&]( uint32_t row_id ) noexcept {
                        if ( out_aligned < aligned_r ) {
                            out_perm[out_aligned++] = row_id;
                        } else if ( out_prefix < aligned_l ) {
                            out_perm[out_prefix++] = row_id;
                        } else {
                            out_perm[out_suffix++] = row_id;
                        }
                    };

                    size_t n_open = 0;
                    int last_j = -1;

                    for ( size_t i = base; i < lim; ++i ) {
                        const uint32_t r = static_cast<uint32_t>( part_perm[i] );
                        const BottomKSketch<K_CAP>& rsk = row_sk[r];

                        size_t best_j = M_open;
                        float best_score = -1.0f;
                        float best_jac = -1.0f;

                        auto consider = [&]( size_t j ) noexcept {
                            const auto [W_I, W_U] = bottomk_overlap( pool[j].sk, rsk, K );
                            const float jac = ( W_U > 0.0f ) ? ( W_I / W_U ) : 0.0f;
                            const float sc = score_by_jaccard ? jac : W_I;
                            if ( sc > best_score ) {
                                best_score = sc;
                                best_jac = jac;
                                best_j = j;
                            }
                        };

                        bool fast = false;
                        if ( score_by_jaccard && last_j >= 0 &&
                             static_cast<size_t>( last_j ) < n_open ) {
                            consider( static_cast<size_t>( last_j ) );
                            fast = ( best_j == static_cast<size_t>( last_j ) &&
                                     best_jac >= 0.6f );
                        }

                        if ( !fast ) {
                            const int skip_j =
                                ( score_by_jaccard && last_j >= 0 &&
                                  static_cast<size_t>( last_j ) < n_open )
                                    ? last_j
                                    : -1;
                            for ( size_t j = 0; j < n_open; ++j ) {
                                if ( static_cast<int>( j ) == skip_j )
                                    continue;
                                consider( j );
                            }
                        }

                        const float min_th =
                            ( best_j < n_open ) ? th_tbl[pool[best_j].sz] : 1.0f;
                        const float gate_val = score_by_jaccard ? best_jac : best_score;
                        if ( n_open < M_open &&
                             ( best_j == M_open || gate_val < min_th ) ) {
                            const size_t new_j = n_open++;
                            OpenStripe& st = pool[new_j];
                            st.sk = rsk;
                            st.rows[0] = r;
                            st.sz = 1;
                            last_j = static_cast<int>( new_j );
                            continue;
                        }

                        OpenStripe& st = pool[best_j];
                        st.rows[st.sz++] = r;
                        if ( st.sz == b ) {
                            if ( out_aligned + b <= aligned_r ) {
                                for ( size_t t = 0; t < b; ++t )
                                    out_perm[out_aligned++] = st.rows[t];
                            } else {
                                for ( size_t t = 0; t < b; ++t )
                                    emit_unaligned( st.rows[t] );
                            }
                            if ( best_j + 1 < n_open )
                                pool[best_j] = pool[n_open - 1];
                            --n_open;
                            last_j = -1;
                        } else {
                            st.sk = merge_bottomk( st.sk, rsk, K );
                            last_j = static_cast<int>( best_j );
                        }
                    }

                    for ( size_t j = 0; j < n_open; ++j ) {
                        for ( uint8_t t = 0; t < pool[j].sz; ++t )
                            emit_unaligned( pool[j].rows[t] );
                    }
                }
            }
        }

        template <typename DataT, typename intT>
        inline void best_fit_bottomk_pack_partitioned( const CSR<DataT, intT>& A,
                                                       const Bitset& is_hub_col,
                                                       const std::vector<uint32_t>& col_perm_inv,
                                                       unsigned log2_b,
                                                       const std::vector<size_t>& part_perm,
                                                       size_t n_parts,
                                                       size_t b,
                                                       size_t K,
                                                       size_t M_open,
                                                       double open_theta,
                                                       uint64_t seed,
                                                       bool fractional_weights,
                                                       bool score_by_jaccard,
                                                       std::vector<size_t>& out_perm ) {
            dispatch_k_cap( K, [&]( auto k_cap_tag ) {
                constexpr size_t K_CAP = decltype( k_cap_tag )::value;
                best_fit_bottomk_pack_partitioned_impl<K_CAP>( A,
                                                               is_hub_col,
                                                               col_perm_inv,
                                                               log2_b,
                                                               part_perm,
                                                               n_parts,
                                                               b,
                                                               K,
                                                               M_open,
                                                               open_theta,
                                                               seed,
                                                               fractional_weights,
                                                               score_by_jaccard,
                                                               out_perm );
            } );
        }

        // Reference Exact-SPA Best-Fit Multi-Stripe Packer (Ablation 3: ExactSPABestFit):
        // Uses the exact same M_open pool, weights (alpha(e_t) = 1/|e_t| or 1), scoring
        // (W(I)/W(U) or W(I)), and occupancy-scaled threshold theta / (|R| + 1), but
        // maintains explicit column-tile sets per open stripe and queries exact overlap
        // via a timestamped Sparse Accumulator in O(M_open * d_bar) time.
        template <typename DataT, typename intT>
        inline void best_fit_exact_spa_pack( const CSR<DataT, intT>& A,
                                             const Bitset& is_hub_col,
                                             const std::vector<uint32_t>& col_perm_inv,
                                             unsigned log2_b,
                                             const std::vector<size_t>& wave_perm,
                                             size_t b,
                                             size_t M_open,
                                             double open_theta,
                                             bool fractional_weights,
                                             bool score_by_jaccard,
                                             std::vector<size_t>& row_perm ) {
            const size_t N = wave_perm.size();
            const size_t M = static_cast<size_t>( A.cols );
            row_perm.resize( N );
            if ( N == 0 )
                return;
            if ( b <= 1 || M == 0 ) {
                row_perm = wave_perm;
                return;
            }

            M_open = std::clamp<size_t>( M_open, 1, 64 );
            const size_t ntiles = ( M + ( 1ULL << log2_b ) - 1 ) >> log2_b;

            std::vector<uint32_t> tile_arity;
            if ( fractional_weights ) {
                compute_tile_arities( A, is_hub_col, col_perm_inv, log2_b, ntiles, tile_arity );
            }

            std::vector<float> tile_alpha( ntiles, 1.0f );
            const int P = active_threads( N, A.col_ind.size() );
            if ( fractional_weights ) {
#pragma omp parallel for schedule( static ) num_threads( P )
                for ( size_t t = 0; t < ntiles; ++t ) {
                    tile_alpha[t] =
                        1.0f / static_cast<float>( std::max<uint32_t>( 1U, tile_arity[t] ) );
                }
            }

            std::vector<std::vector<uint32_t>> row_tiles;
            build_row_tiles( A, is_hub_col, col_perm_inv, log2_b, row_tiles );

            const float* t_alpha = tile_alpha.data();
            const size_t chunk_stripes = std::max<size_t>( 64, M_open * 8 );
            const size_t chunk_rows = chunk_stripes * b;
            const size_t n_chunks = ( N + chunk_rows - 1 ) / chunk_rows;
            const float theta = static_cast<float>( open_theta );
            float th_tbl[18];
            for ( size_t s = 0; s < 18; ++s )
                th_tbl[s] = theta / static_cast<float>( s + 1 );

#pragma omp parallel num_threads( P )
            {
                struct OpenStripe {
                    std::vector<uint32_t> tiles;
                    float w_sum = 0.0f;
                    uint32_t rows[16];
                    uint8_t sz = 0;
                };
                std::vector<OpenStripe> pool( M_open );
                std::vector<uint32_t> spa_stamp( std::max<size_t>( 1, ntiles ), 0 );
                uint32_t spa_cur = 0;

                auto next_stamp = [&]() noexcept -> uint32_t {
                    if ( ++spa_cur == 0 ) {
                        std::fill( spa_stamp.begin(), spa_stamp.end(), 0 );
                        spa_cur = 1;
                    }
                    return spa_cur;
                };

#pragma omp for schedule( dynamic, 1 )
                for ( size_t ch = 0; ch < n_chunks; ++ch ) {
                    const size_t base = ch * chunk_rows;
                    const size_t lim = std::min( N, base + chunk_rows );
                    size_t out_pos = base;
                    size_t n_open = 0;
                    int last_j = -1;

                    for ( size_t i = base; i < lim; ++i ) {
                        const uint32_t r = static_cast<uint32_t>( wave_perm[i] );
                        const auto& rt = row_tiles[r];

                        // Scatter incoming row tiles into timestamped SPA
                        const uint32_t row_tag = next_stamp();
                        float row_w = 0.0f;
                        for ( uint32_t t : rt ) {
                            spa_stamp[t] = row_tag;
                            row_w += t_alpha[t];
                        }

                        size_t best_j = M_open;
                        float best_score = -1.0f;
                        float best_jac = -1.0f;

                        auto consider = [&]( size_t j ) noexcept {
                            const auto& st_tiles = pool[j].tiles;
                            float W_I = 0.0f;
                            for ( uint32_t t : st_tiles ) {
                                if ( spa_stamp[t] == row_tag )
                                    W_I += t_alpha[t];
                            }
                            const float W_U = pool[j].w_sum + row_w - W_I;
                            const float jac = ( W_U > 0.0f ) ? ( W_I / W_U ) : 0.0f;
                            const float sc = score_by_jaccard ? jac : W_I;
                            if ( sc > best_score ) {
                                best_score = sc;
                                best_jac = jac;
                                best_j = j;
                            }
                        };

                        bool fast = false;
                        if ( score_by_jaccard && last_j >= 0 &&
                             static_cast<size_t>( last_j ) < n_open ) {
                            consider( static_cast<size_t>( last_j ) );
                            fast = ( best_j == static_cast<size_t>( last_j ) &&
                                     best_jac >= 0.6f );
                        }

                        if ( !fast ) {
                            const int skip_j =
                                ( score_by_jaccard && last_j >= 0 &&
                                  static_cast<size_t>( last_j ) < n_open )
                                    ? last_j
                                    : -1;
                            for ( size_t j = 0; j < n_open; ++j ) {
                                if ( static_cast<int>( j ) == skip_j )
                                    continue;
                                consider( j );
                            }
                        }

                        const float min_th =
                            ( best_j < n_open ) ? th_tbl[pool[best_j].sz] : 1.0f;
                        const float gate_val = score_by_jaccard ? best_jac : best_score;
                        if ( n_open < M_open &&
                             ( best_j == M_open || gate_val < min_th ) ) {
                            const size_t new_j = n_open++;
                            OpenStripe& st = pool[new_j];
                            st.tiles = rt;
                            st.w_sum = row_w;
                            st.rows[0] = r;
                            st.sz = 1;
                            last_j = static_cast<int>( new_j );
                            continue;
                        }

                        OpenStripe& st = pool[best_j];
                        st.rows[st.sz++] = r;
                        if ( st.sz == b ) {
                            for ( size_t t = 0; t < b; ++t )
                                row_perm[out_pos++] = st.rows[t];
                            if ( best_j + 1 < n_open )
                                pool[best_j] = std::move( pool[n_open - 1] );
                            --n_open;
                            last_j = -1;
                        } else {
                            // Merge incoming row tiles into winning stripe via SPA dedup
                            const uint32_t merge_tag = next_stamp();
                            for ( uint32_t t : st.tiles )
                                spa_stamp[t] = merge_tag;
                            for ( uint32_t t : rt ) {
                                if ( spa_stamp[t] != merge_tag ) {
                                    spa_stamp[t] = merge_tag;
                                    st.tiles.push_back( t );
                                    st.w_sum += t_alpha[t];
                                }
                            }
                            last_j = static_cast<int>( best_j );
                        }
                    }

                    for ( size_t j = 0; j < n_open; ++j ) {
                        for ( uint8_t t = 0; t < pool[j].sz; ++t )
                            row_perm[out_pos++] = pool[j].rows[t];
                    }
                }
            }
        }

        // ====================================================================
        // MODE 1 (HALO-BLOCK): WAVEFRONT TRAVERSAL + SPA GUARDED PACKING
        // ====================================================================
        template <typename DataT, typename intT, typename AffinityFn>
        inline void la_wavefront_symmetric_fn( const CSR<DataT, intT>& A,
                                               const std::vector<size_t>& rdeg,
                                               const Bitset& is_hub,
                                               AffinityFn&& affinity,
                                               std::vector<size_t>& perm ) {
            const size_t N = static_cast<size_t>( A.rows );
            perm.resize( N );
            if ( N == 0 )
                return;

            // Single compact 4-byte (hub<<31 | deg32) array (halves cache pressure vs size_t rdeg)
            // + L2-resident Bitset vis (8x smaller than uint8_t[N] — fits 1.47M rows in 184 KB!).
            std::vector<uint32_t> hub_deg32( N );
            uint32_t max_deg = 0;
            const int P_init = active_threads( N, N );
#pragma omp parallel for reduction( max : max_deg ) schedule( static ) num_threads( P_init )
            for ( size_t i = 0; i < N; ++i ) {
                const uint32_t d = static_cast<uint32_t>(
                    std::min<size_t>( rdeg[i], static_cast<size_t>( 0x7FFFFFFFU ) ) );
                hub_deg32[i] = ( is_hub.test( i ) ? 0x80000000U : 0U ) | d;
                if ( d > max_deg )
                    max_deg = d;
            }

            std::vector<uint32_t> deg_order( N );
            if ( max_deg <= 65536U || max_deg <= N * 2 ) {
                std::vector<uint32_t> cnt_deg( static_cast<size_t>( max_deg ) + 2, 0 );
                for ( size_t i = 0; i < N; ++i )
                    ++cnt_deg[( hub_deg32[i] & 0x7FFFFFFFU ) + 1];
                for ( size_t d = 0; d <= max_deg; ++d )
                    cnt_deg[d + 1] += cnt_deg[d];
                for ( uint32_t i = 0; i < static_cast<uint32_t>( N ); ++i )
                    deg_order[cnt_deg[hub_deg32[i] & 0x7FFFFFFFU]++] = i;
            } else {
                std::iota( deg_order.begin(), deg_order.end(), 0U );
                std::sort( deg_order.begin(), deg_order.end(), [&]( uint32_t a, uint32_t b ) {
                    return ( hub_deg32[a] & 0x7FFFFFFFU ) < ( hub_deg32[b] & 0x7FFFFFFFU );
                } );
            }

            std::vector<uint8_t> vis( N, 0 );
            std::vector<uint32_t> bfs_q;
            bfs_q.reserve( std::min<size_t>( N, 8192 ) );
            std::vector<uint16_t> bfs_stamp( N, 0 );
            uint16_t cur_bfs = 0;

            std::vector<uint64_t> nbr_keys;
            nbr_keys.reserve( 256 );
            struct TieCand {
                float jac;
                uint32_t v;
            };
            std::vector<TieCand> tie_buf;
            tie_buf.reserve( 64 );

            const intT* rptr = A.row_ptr.data();
            const intT* cind = A.col_ind.data();
            const uint32_t* hd32 = hub_deg32.data();
            uint8_t* vis_p = vis.data();

            size_t out_pos = 0;
            size_t seed_cursor = 0;
            while ( seed_cursor < N && ( hd32[deg_order[seed_cursor]] & 0x7FFFFFFFU ) == 0 ) {
                uint32_t u = deg_order[seed_cursor++];
                vis_p[u] = 1;
                perm[out_pos++] = u;
            }

            auto find_peripheral_seed = [&]( uint32_t start ) -> uint32_t {
                uint32_t r = start;
                for ( int pass = 0; pass < 2; ++pass ) {
                    if ( ++cur_bfs == 0 ) {
                        std::fill( bfs_stamp.begin(), bfs_stamp.end(), 0 );
                        cur_bfs = 1;
                    }
                    bfs_q.clear();
                    bfs_q.push_back( r );
                    bfs_stamp[r] = cur_bfs;
                    size_t head = 0;
                    size_t level_begin = 0;
                    while ( head < bfs_q.size() && bfs_q.size() < 2048 ) {
                        size_t level_end = bfs_q.size();
                        level_begin = head;
                        while ( head < level_end && bfs_q.size() < 2048 ) {
                            uint32_t u = bfs_q[head++];
                            for ( intT k = rptr[u]; k < rptr[u + 1]; ++k ) {
                                uint32_t v = static_cast<uint32_t>( cind[k] );
                                if ( v >= N || vis_p[v] || bfs_stamp[v] == cur_bfs )
                                    continue;
                                if ( ( hd32[v] & 0x80000000U ) && bfs_q.size() > 16 )
                                    continue;
                                bfs_stamp[v] = cur_bfs;
                                bfs_q.push_back( v );
                            }
                        }
                    }
                    uint32_t best_cand = r;
                    uint32_t best_deg = std::numeric_limits<uint32_t>::max();
                    for ( size_t i = level_begin; i < bfs_q.size(); ++i ) {
                        uint32_t cand = bfs_q[i];
                        const uint32_t hdv = hd32[cand];
                        if ( !( hdv & 0x80000000U ) && hdv < best_deg ) {
                            best_deg = hdv;
                            best_cand = cand;
                        }
                    }
                    if ( best_cand == r )
                        break;
                    r = best_cand;
                }
                return r;
            };

            for ( ; seed_cursor < N; ++seed_cursor ) {
                uint32_t seed_cand = deg_order[seed_cursor];
                if ( vis_p[seed_cand] )
                    continue;

                uint32_t root = find_peripheral_seed( seed_cand );
                const size_t comp_start = out_pos;
                vis_p[root] = 1;
                perm[out_pos++] = root;

                size_t head = comp_start;
                while ( head < out_pos ) {
                    const uint32_t u = static_cast<uint32_t>( perm[head++] );
                    const size_t nbr_start = out_pos;

                    const intT ks = rptr[u];
                    const intT ke = rptr[u + 1];
                    for ( intT k = ks; k < ke; ++k ) {
                        const uint32_t v = static_cast<uint32_t>( cind[k] );
                        if ( v < N && !vis_p[v] ) {
                            vis_p[v] = 1;
                            perm[out_pos++] = v;
                        }
                    }

                    const size_t cnt = out_pos - nbr_start;
                    if ( cnt > 1 ) {
                        nbr_keys.resize( cnt );
                        uint64_t* nk = nbr_keys.data();
                        for ( size_t idx = 0; idx < cnt; ++idx ) {
                            const uint32_t v = static_cast<uint32_t>( perm[nbr_start + idx] );
                            nk[idx] = ( static_cast<uint64_t>( hd32[v] ) << 32 ) |
                                      static_cast<uint64_t>( v );
                        }
                        if ( cnt <= 16 ) {
                            for ( size_t i = 1; i < cnt; ++i ) {
                                const uint64_t x = nk[i];
                                size_t j = i;
                                while ( j > 0 && nk[j - 1] > x ) {
                                    nk[j] = nk[j - 1];
                                    --j;
                                }
                                nk[j] = x;
                            }
                        } else {
                            std::sort( nk, nk + cnt );
                        }

                        // Evaluate sketch affinity lazily only on contiguous (hub, deg) tied runs.
                        for ( size_t beg = 0; beg < cnt; ) {
                            const uint32_t key_hi = static_cast<uint32_t>( nk[beg] >> 32 );
                            size_t end = beg + 1;
                            while ( end < cnt && static_cast<uint32_t>( nk[end] >> 32 ) == key_hi )
                                ++end;
                            const size_t run_len = end - beg;
                            if ( run_len == 2 ) {
                                const uint32_t v0 = static_cast<uint32_t>( nk[beg] );
                                const uint32_t v1 = static_cast<uint32_t>( nk[beg + 1] );
                                const float j0 = affinity( u, v0 );
                                const float j1 = affinity( u, v1 );
                                if ( j1 > j0 ) {
                                    perm[nbr_start + beg] = v1;
                                    perm[nbr_start + beg + 1] = v0;
                                } else {
                                    perm[nbr_start + beg] = v0;
                                    perm[nbr_start + beg + 1] = v1;
                                }
                            } else if ( run_len > 2 ) {
                                tie_buf.resize( run_len );
                                for ( size_t k = 0; k < run_len; ++k ) {
                                    const uint32_t v = static_cast<uint32_t>( nk[beg + k] );
                                    tie_buf[k] = { affinity( u, v ), v };
                                }
                                std::sort( tie_buf.begin(),
                                           tie_buf.end(),
                                           []( const TieCand& a, const TieCand& b_node ) {
                                               if ( a.jac != b_node.jac )
                                                   return a.jac > b_node.jac;
                                               return a.v < b_node.v;
                                           } );
                                for ( size_t k = 0; k < run_len; ++k )
                                    perm[nbr_start + beg + k] = tie_buf[k].v;
                            } else {
                                perm[nbr_start + beg] = static_cast<uint32_t>( nk[beg] );
                            }
                            beg = end;
                        }
                    }
                }
                std::reverse( perm.begin() + static_cast<ptrdiff_t>( comp_start ),
                              perm.begin() + static_cast<ptrdiff_t>( out_pos ) );
            }
        }

        template <size_t K_CAP, typename DataT, typename intT>
        inline void la_wavefront_symmetric( const CSR<DataT, intT>& A,
                                            const std::vector<size_t>& rdeg,
                                            const Bitset& is_hub,
                                            const std::vector<BottomKSketch<K_CAP>>& sk,
                                            size_t K,
                                            std::vector<size_t>& perm ) {
            const size_t K_eff = std::min<size_t>( K, K_CAP );
            la_wavefront_symmetric_fn(
                A,
                rdeg,
                is_hub,
                [&]( uint32_t u, uint32_t v ) noexcept -> float {
                    return bottomk_jaccard( sk[u], sk[v], K_eff );
                },
                perm );
        }

        template <typename DataT, typename intT>
        inline void build_transpose_csr( const CSR<DataT, intT>& A,
                                         const std::vector<size_t>& cdeg,
                                         CSR<uint8_t, size_t>& AT ) {
            const size_t N = static_cast<size_t>( A.rows );
            const size_t M = static_cast<size_t>( A.cols );
            const size_t nnz = A.col_ind.size();
            AT.rows = M;
            AT.cols = N;
            AT.pattern_only = true;
            AT.row_ptr.assign( M + 1, 0 );
            for ( size_t c = 0; c < M; ++c )
                AT.row_ptr[c + 1] = AT.row_ptr[c] + cdeg[c];
            AT.col_ind.resize( nnz );
            std::vector<size_t> head( AT.row_ptr.begin(), AT.row_ptr.begin() + M );
            for ( size_t r = 0; r < N; ++r ) {
                for ( intT k = A.row_ptr[r]; k < A.row_ptr[r + 1]; ++k ) {
                    size_t c = static_cast<size_t>( A.col_ind[k] );
                    AT.col_ind[head[c]++] = r;
                }
            }
        }

        // Stripe-Coherent Column Ordering:
        // Given `row_perm`, packs newly discovered columns sharing high multiplicity
        // within the same b-tall row stripe into contiguous b-wide column tiles.
        template <typename DataT, typename intT>
        inline void stripe_coherent_col_order( const CSR<DataT, intT>& A,
                                               const std::vector<size_t>& cdeg,
                                               const Bitset& is_hub_col,
                                               const std::vector<size_t>& row_perm,
                                               size_t b,
                                               std::vector<uint32_t>& col_perm,
                                               std::vector<uint32_t>& col_perm_inv ) {
            const size_t N = static_cast<size_t>( A.rows );
            const size_t M = static_cast<size_t>( A.cols );
            col_perm.resize( M );
            col_perm_inv.resize( M );
            if ( M == 0 )
                return;

            std::vector<uint8_t> col_placed( M, 0 );
            std::vector<uint16_t> stripe_cnt( M, 0 );
            size_t out_c = 0;

            for ( size_t s_beg = 0; s_beg < N; s_beg += b ) {
                const size_t s_end = std::min( N, s_beg + b );
                const size_t c_start = out_c;

                for ( size_t i = s_beg; i < s_end; ++i ) {
                    const size_t r = row_perm[i];
                    for ( intT k = A.row_ptr[r]; k < A.row_ptr[r + 1]; ++k ) {
                        const uint32_t c = static_cast<uint32_t>( A.col_ind[k] );
                        if ( is_hub_col.test( c ) )
                            continue;
                        if ( !col_placed[c] ) {
                            col_placed[c] = 1;
                            col_perm[out_c++] = c;
                        }
                        if ( stripe_cnt[c] < 65535U )
                            ++stripe_cnt[c];
                    }
                }

                if ( out_c - c_start > 1 ) {
                    std::sort( col_perm.begin() + static_cast<ptrdiff_t>( c_start ),
                               col_perm.begin() + static_cast<ptrdiff_t>( out_c ),
                               [&]( uint32_t a, uint32_t b_col ) {
                                   if ( stripe_cnt[a] != stripe_cnt[b_col] )
                                       return stripe_cnt[a] > stripe_cnt[b_col];
                                   if ( cdeg[a] != cdeg[b_col] )
                                       return cdeg[a] < cdeg[b_col];
                                   return a < b_col;
                               } );
                }

                for ( size_t i = s_beg; i < s_end; ++i ) {
                    const size_t r = row_perm[i];
                    for ( intT k = A.row_ptr[r]; k < A.row_ptr[r + 1]; ++k )
                        stripe_cnt[static_cast<size_t>( A.col_ind[k] )] = 0;
                }
            }

            const size_t rem_start = out_c;
            for ( uint32_t c = 0; c < static_cast<uint32_t>( M ); ++c ) {
                if ( !col_placed[c] )
                    col_perm[out_c++] = c;
            }
            std::sort( col_perm.begin() + static_cast<ptrdiff_t>( rem_start ),
                       col_perm.end(),
                       [&]( uint32_t a, uint32_t b_col ) {
                           if ( cdeg[a] != cdeg[b_col] )
                               return cdeg[a] < cdeg[b_col];
                           return a < b_col;
                       } );

            const int P = active_threads( M, M );
#pragma omp parallel for schedule( static ) num_threads( P )
            for ( size_t j = 0; j < M; ++j )
                col_perm_inv[col_perm[j]] = static_cast<uint32_t>( j );
        }

        template <typename DataT, typename intT, typename AffinityFn>
        inline void la_wavefront_bipartite_fn( const CSR<DataT, intT>& A,
                                               const CSR<uint8_t, size_t>& AT,
                                               const std::vector<size_t>& rdeg,
                                               const std::vector<size_t>& cdeg,
                                               const Bitset& is_hub_row,
                                               const Bitset& is_hub_col,
                                               AffinityFn&& affinity,
                                               std::vector<size_t>& row_perm,
                                               std::vector<uint32_t>& col_perm,
                                               std::vector<uint32_t>& col_perm_inv ) {
            const size_t N = static_cast<size_t>( A.rows );
            const size_t M = static_cast<size_t>( A.cols );
            row_perm.resize( N );
            col_perm.resize( M );
            col_perm_inv.resize( M );

            std::vector<uint32_t> deg_order( N );
            std::iota( deg_order.begin(), deg_order.end(), 0U );
            std::sort( deg_order.begin(), deg_order.end(), [&]( uint32_t a, uint32_t b ) {
                return rdeg[a] < rdeg[b];
            } );

            std::vector<uint8_t> vis_r( N, 0 );
            std::vector<uint8_t> vis_c( M, 0 );
            size_t out_r = 0;

            struct NbrCand {
                uint8_t hub;
                size_t score;
                float jac;
                uint32_t v;
            };
            std::vector<NbrCand> nbr_cands;
            nbr_cands.reserve( 256 );

            size_t cursor = 0;
            while ( cursor < N && rdeg[deg_order[cursor]] == 0 ) {
                uint32_t r = deg_order[cursor++];
                vis_r[r] = 1;
                row_perm[out_r++] = r;
            }

            std::vector<std::pair<uint32_t, uint32_t>> hub_leaves;
            for ( ; cursor < N; ++cursor ) {
                uint32_t root = deg_order[cursor];
                if ( vis_r[root] )
                    continue;
                // Check if root has any non-hub column; if all its columns are hubs
                // (star-graph leaf), defer and group with sibling leaves of the same hub.
                bool has_core_col = false;
                uint32_t best_hub_c = std::numeric_limits<uint32_t>::max();
                size_t best_hub_deg = std::numeric_limits<size_t>::max();
                for ( intT k = A.row_ptr[root]; k < A.row_ptr[root + 1]; ++k ) {
                    const uint32_t c = static_cast<uint32_t>( A.col_ind[k] );
                    if ( !is_hub_col.test( c ) ) {
                        has_core_col = true;
                        break;
                    }
                    if ( cdeg[c] < best_hub_deg ) {
                        best_hub_deg = cdeg[c];
                        best_hub_c = c;
                    }
                }
                if ( !has_core_col ) {
                    vis_r[root] = 1;
                    hub_leaves.emplace_back( best_hub_c, root );
                    continue;
                }

                const size_t comp_start = out_r;
                vis_r[root] = 1;
                row_perm[out_r++] = root;

                size_t head = comp_start;
                while ( head < out_r ) {
                    const uint32_t u = static_cast<uint32_t>( row_perm[head++] );
                    const size_t nbr_start = out_r;

                    for ( intT k = A.row_ptr[u]; k < A.row_ptr[u + 1]; ++k ) {
                        const size_t c = static_cast<size_t>( A.col_ind[k] );
                        if ( vis_c[c] || is_hub_col.test( c ) )
                            continue;
                        vis_c[c] = 1;
                        for ( size_t idx = AT.row_ptr[c]; idx < AT.row_ptr[c + 1]; ++idx ) {
                            const uint32_t v = static_cast<uint32_t>( AT.col_ind[idx] );
                            if ( !vis_r[v] ) {
                                vis_r[v] = 1;
                                row_perm[out_r++] = v;
                            }
                        }
                    }

                    const size_t cnt = out_r - nbr_start;
                    if ( cnt > 1 ) {
                        nbr_cands.resize( cnt );
                        for ( size_t idx = 0; idx < cnt; ++idx ) {
                            const uint32_t v = static_cast<uint32_t>( row_perm[nbr_start + idx] );
                            const uint8_t hv = is_hub_row.test( v ) ? 1U : 0U;
                            nbr_cands[idx] = { hv, rdeg[v], 0.0f, v };
                        }
                        std::sort( nbr_cands.begin(),
                                   nbr_cands.end(),
                                   []( const NbrCand& a, const NbrCand& b_node ) {
                                       if ( a.hub != b_node.hub )
                                           return a.hub < b_node.hub;
                                       if ( a.score != b_node.score )
                                           return a.score < b_node.score;
                                       return a.v < b_node.v;
                                   } );
                        // Evaluate sketch affinity lazily only on contiguous (hub, deg) tied runs.
                        for ( size_t beg = 0; beg < cnt; ) {
                            size_t end = beg + 1;
                            while ( end < cnt && nbr_cands[end].hub == nbr_cands[beg].hub &&
                                    nbr_cands[end].score == nbr_cands[beg].score )
                                ++end;
                            if ( end - beg >= 2 ) {
                                for ( size_t k = beg; k < end; ++k )
                                    nbr_cands[k].jac = affinity( u, nbr_cands[k].v );
                                std::sort(
                                    nbr_cands.begin() + static_cast<ptrdiff_t>( beg ),
                                    nbr_cands.begin() + static_cast<ptrdiff_t>( end ),
                                    []( const NbrCand& a, const NbrCand& b_node ) {
                                        if ( a.jac != b_node.jac )
                                            return a.jac > b_node.jac;
                                        return a.v < b_node.v;
                                    } );
                            }
                            beg = end;
                        }
                        for ( size_t idx = 0; idx < cnt; ++idx )
                            row_perm[nbr_start + idx] = nbr_cands[idx].v;
                    }
                }
                std::reverse( row_perm.begin() + static_cast<ptrdiff_t>( comp_start ),
                              row_perm.begin() + static_cast<ptrdiff_t>( out_r ) );
            }

            if ( !hub_leaves.empty() ) {
                std::sort( hub_leaves.begin(), hub_leaves.end() );
                for ( const auto& [hc, r] : hub_leaves ) {
                    (void)hc;
                    row_perm[out_r++] = r;
                }
            }

            std::vector<uint8_t> col_placed( M, 0 );
            size_t out_c = 0;
            for ( size_t i = 0; i < N; ++i ) {
                const size_t r = row_perm[i];
                const size_t c_start = out_c;
                for ( intT k = A.row_ptr[r]; k < A.row_ptr[r + 1]; ++k ) {
                    const uint32_t c = static_cast<uint32_t>( A.col_ind[k] );
                    if ( !col_placed[c] && !is_hub_col.test( c ) ) {
                        col_placed[c] = 1;
                        col_perm[out_c++] = c;
                    }
                }
                if ( out_c - c_start > 1 ) {
                    std::sort( col_perm.begin() + static_cast<ptrdiff_t>( c_start ),
                               col_perm.begin() + static_cast<ptrdiff_t>( out_c ),
                               [&]( uint32_t a, uint32_t b_col ) {
                                   return cdeg[a] < cdeg[b_col];
                               } );
                }
            }
            const size_t rem_start = out_c;
            for ( uint32_t c = 0; c < static_cast<uint32_t>( M ); ++c ) {
                if ( !col_placed[c] )
                    col_perm[out_c++] = c;
            }
            std::sort( col_perm.begin() + static_cast<ptrdiff_t>( rem_start ),
                       col_perm.end(),
                       [&]( uint32_t a, uint32_t b_col ) {
                           return cdeg[a] < cdeg[b_col];
                       } );

            const int P = active_threads( M, M );
#pragma omp parallel for schedule( static ) num_threads( P )
            for ( size_t j = 0; j < M; ++j )
                col_perm_inv[col_perm[j]] = static_cast<uint32_t>( j );
        }

        template <size_t K_CAP, typename DataT, typename intT>
        inline void la_wavefront_bipartite( const CSR<DataT, intT>& A,
                                            const CSR<uint8_t, size_t>& AT,
                                            const std::vector<size_t>& rdeg,
                                            const std::vector<size_t>& cdeg,
                                            const Bitset& is_hub_row,
                                            const Bitset& is_hub_col,
                                            const std::vector<BottomKSketch<K_CAP>>& sk_row,
                                            size_t K,
                                            std::vector<size_t>& row_perm,
                                            std::vector<uint32_t>& col_perm,
                                            std::vector<uint32_t>& col_perm_inv ) {
            const size_t K_eff = std::min<size_t>( K, K_CAP );
            la_wavefront_bipartite_fn(
                A,
                AT,
                rdeg,
                cdeg,
                is_hub_row,
                is_hub_col,
                [&]( uint32_t u, uint32_t v ) noexcept -> float {
                    return bottomk_jaccard( sk_row[u], sk_row[v], K_eff );
                },
                row_perm,
                col_perm,
                col_perm_inv );
        }

        // Thread-local Timestamped SPA Workspace for 1-stripe GuardedSPA packing.
        struct alignas( 64 ) Workspace {
            std::vector<uint32_t> stamp;
            uint32_t cur = 1;
            std::vector<uint32_t> buf_row;
            std::vector<uint32_t> buf_wi;
            std::vector<uint32_t> win_ptr;
            std::vector<uint32_t> win_tids;

            void init( size_t ntiles, size_t buf_n ) {
                stamp.assign( std::max<size_t>( 1, ntiles ), 0 );
                cur = 1;
                buf_row.resize( buf_n );
                buf_wi.resize( buf_n );
                win_ptr.resize( buf_n + 1, 0 );
                win_tids.reserve( buf_n * 32 );
            }

            inline void next_stripe() {
                if ( ++cur == 0 ) {
                    std::fill( stamp.begin(), stamp.end(), 0 );
                    cur = 1;
                }
            }
        };

        template <typename DataT, typename intT>
        inline void guarded_pack_wavefront( const CSR<DataT, intT>& A,
                                            const Bitset& is_hub_col,
                                            const std::vector<uint32_t>& col_perm_inv,
                                            unsigned log2_b,
                                            const std::vector<size_t>& wave_perm,
                                            size_t b,
                                            double lambda,
                                            size_t W,
                                            std::vector<size_t>& row_perm ) {
            const size_t N = wave_perm.size();
            row_perm.resize( N );
            if ( N == 0 )
                return;
            if ( W == 0 || b <= 1 ) {
                row_perm = wave_perm;
                return;
            }

            const size_t M = static_cast<size_t>( A.cols );
            const size_t ntiles = ( M + b - 1 ) / b;
            const uint32_t* cpinv = col_perm_inv.data();
            const size_t win_stripes = std::max<size_t>( 2, std::min<size_t>( W, 8 ) );
            const size_t win_rows = win_stripes * b;
            const size_t n_windows = ( N + win_rows - 1 ) / win_rows;
            const size_t max_look = std::min<size_t>( W, 2 * b );
            const int P = active_threads( N, A.col_ind.size() );

#pragma omp parallel num_threads( P )
            {
                Workspace ws;
                ws.init( ntiles, win_rows );
                const double keep = ( 1.0 - lambda ) * 0.5;
                uint32_t* rbuf = ws.buf_row.data();
                uint32_t* wibuf = ws.buf_wi.data();

#pragma omp for schedule( dynamic, 4 )
                for ( size_t w_idx = 0; w_idx < n_windows; ++w_idx ) {
                    const size_t base = w_idx * win_rows;
                    const size_t lim = std::min( N, base + win_rows );
                    const size_t L = lim - base;

                    ws.win_tids.clear();
                    ws.win_ptr[0] = 0;
                    for ( size_t i = 0; i < L; ++i ) {
                        uint32_t r = static_cast<uint32_t>( wave_perm[base + i] );
                        rbuf[i] = r;
                        wibuf[i] = static_cast<uint32_t>( i );
                        size_t start_off = ws.win_tids.size();
                        for ( intT k = A.row_ptr[r]; k < A.row_ptr[r + 1]; ++k ) {
                            size_t c = static_cast<size_t>( A.col_ind[k] );
                            if ( is_hub_col.test( c ) )
                                continue;
                            ws.win_tids.push_back( cpinv[c] >> log2_b );
                        }
                        auto it_beg =
                            ws.win_tids.begin() + static_cast<ptrdiff_t>( start_off );
                        std::sort( it_beg, ws.win_tids.end() );
                        ws.win_tids.erase( std::unique( it_beg, ws.win_tids.end() ),
                                           ws.win_tids.end() );
                        ws.win_ptr[i + 1] = static_cast<uint32_t>( ws.win_tids.size() );
                    }

                    const uint32_t* tids = ws.win_tids.data();
                    uint32_t* st = ws.stamp.data();

                    for ( size_t pos = 0; pos < L; ++pos ) {
                        if ( ( pos % b ) == 0 ) {
                            ws.next_stripe();
                            uint32_t wi = wibuf[pos];
                            uint32_t s = ws.win_ptr[wi], e = ws.win_ptr[wi + 1];
                            uint32_t cur_st = ws.cur;
                            for ( uint32_t k = s; k < e; ++k )
                                st[tids[k]] = cur_st;
                            row_perm[base + pos] = rbuf[pos];
                            continue;
                        }

                        auto eval_overlap = [&]( size_t slot ) noexcept {
                            uint32_t wi = wibuf[slot];
                            uint32_t s = ws.win_ptr[wi], e = ws.win_ptr[wi + 1];
                            uint32_t ov = 0, cur_st = ws.cur;
                            for ( uint32_t k = s; k < e; ++k )
                                if ( st[tids[k]] == cur_st )
                                    ++ov;
                            return std::pair<uint32_t, uint32_t>{ ov, e - s };
                        };

                        auto [ov_pos, tot_pos] = eval_overlap( pos );
                        size_t best = pos;

                        if ( tot_pos > 0 &&
                             static_cast<double>( ov_pos ) <
                                 keep * static_cast<double>( tot_pos ) ) {
                            uint32_t best_ov = ov_pos;
                            uint32_t best_tot = tot_pos;
                            const size_t le = std::min( L - 1, pos + max_look );

                            for ( size_t pr = pos + 1; pr <= le; ++pr ) {
                                auto [ov_pr, tot_pr] = eval_overlap( pr );
                                if ( ov_pr > best_ov + 1 &&
                                     static_cast<uint64_t>( ov_pr ) * best_tot >
                                         static_cast<uint64_t>( best_ov ) * tot_pr ) {
                                    best_ov = ov_pr;
                                    best_tot = tot_pr;
                                    best = pr;
                                    if ( static_cast<double>( ov_pr ) >=
                                         keep * static_cast<double>( tot_pr ) )
                                        break;
                                }
                            }

                            if ( best != pos ) {
                                uint32_t pick_r = rbuf[best];
                                uint32_t pick_w = wibuf[best];
                                for ( size_t k = best; k > pos; --k ) {
                                    rbuf[k] = rbuf[k - 1];
                                    wibuf[k] = wibuf[k - 1];
                                }
                                rbuf[pos] = pick_r;
                                wibuf[pos] = pick_w;
                            }
                        }

                        uint32_t wi = wibuf[pos];
                        uint32_t s = ws.win_ptr[wi], e = ws.win_ptr[wi + 1];
                        uint32_t cur_st = ws.cur;
                        for ( uint32_t k = s; k < e; ++k )
                            st[tids[k]] = cur_st;
                        row_perm[base + pos] = rbuf[pos];
                    }
                }
            }
        }

        // ====================================================================
        // MODE 2 (HALO-PART): BOTTOM-K MAX-AFFINITY COMMUNITY ORDERING
        //                     + DYADIC LIVE-GAIN FM BISECTION + CUT-GUARDED BALANCE
        // ====================================================================
        template <typename DataT, typename intT, typename AffinityFn>
        inline void la_affinity_order_fn( const CSR<DataT, intT>& A,
                                          const CSR<uint8_t, size_t>* AT_opt,
                                          const std::vector<size_t>& rdeg,
                                          const Bitset& is_hub_row,
                                          const Bitset& is_hub_col,
                                          AffinityFn&& affinity,
                                          std::vector<size_t>& perm ) {
            const size_t N = static_cast<size_t>( A.rows );
            const size_t M = static_cast<size_t>( A.cols );
            perm.resize( N );
            if ( N == 0 )
                return;

            std::vector<uint32_t> deg_order( N );
            std::iota( deg_order.begin(), deg_order.end(), 0U );
            std::sort( deg_order.begin(), deg_order.end(), [&]( uint32_t a, uint32_t b ) {
                return rdeg[a] < rdeg[b];
            } );

            std::vector<uint8_t> vis( N, 0 );
            std::vector<uint32_t> conn( N, 0 );
            std::vector<uint32_t> best_sc( N, 0 );
            std::vector<uint8_t> vis_col( M, 0 );
            const bool is_sq = ( N == M );

            std::vector<float> inv_sqrt_deg( N );
            const int P = active_threads( N, N );
#pragma omp parallel for schedule( static ) num_threads( P )
            for ( size_t u = 0; u < N; ++u ) {
                float denom = std::sqrt( static_cast<float>( rdeg[u] ) + 4.0f );
                if ( is_hub_row.test( u ) )
                    denom *= 4.0f;
                inv_sqrt_deg[u] = std::max( 1.0f, std::round( 1024.0f / denom ) );
            }

            struct HeapItem {
                uint32_t score;
                uint32_t u;
                bool operator<( const HeapItem& o ) const noexcept {
                    return score < o.score;
                }
            };
            std::vector<HeapItem> pq_buf;
            pq_buf.reserve( std::min<size_t>( N * 2, 1 << 20 ) );
            std::priority_queue<HeapItem, std::vector<HeapItem>> pq(
                std::less<HeapItem>{}, std::move( pq_buf ) );

            const intT* rptr = A.row_ptr.data();
            const intT* cind = A.col_ind.data();
            uint8_t* vis_p = vis.data();
            uint32_t* conn_p = conn.data();
            uint32_t* bsc_p = best_sc.data();
            const float* isd_p = inv_sqrt_deg.data();

            size_t out_pos = 0;
            size_t seed_cursor = 0;
            while ( seed_cursor < N && rdeg[deg_order[seed_cursor]] == 0 ) {
                uint32_t u = deg_order[seed_cursor++];
                vis_p[u] = 1;
                perm[out_pos++] = u;
            }

            for ( ; seed_cursor < N; ++seed_cursor ) {
                uint32_t root = deg_order[seed_cursor];
                if ( vis_p[root] )
                    continue;

                pq.push( { 1U, root } );
                while ( !pq.empty() ) {
                    uint32_t u = pq.top().u;
                    pq.pop();
                    if ( vis_p[u] )
                        continue;
                    vis_p[u] = 1;
                    perm[out_pos++] = u;

                    auto relax_nbr = [&]( uint32_t v, uint32_t edge_wt ) noexcept {
                        if ( v >= N || vis_p[v] )
                            return;
                        const uint32_t c_v = ( conn_p[v] += edge_wt );
                        const float isd = isd_p[v];
                        const float base_v = static_cast<float>( c_v ) * 4.0f + 1.0f;
                        // Exact upper-bound pruning: since jac <= 1.0f, if max possible score
                        // cannot beat bsc_p[v], skip affinity(u, v) and pq.push completely!
                        const float max_raw = ( base_v + 32.0f ) * isd;
                        const uint32_t max_sc =
                            ( max_raw >= 4294967040.0f )
                                ? std::numeric_limits<uint32_t>::max()
                                : static_cast<uint32_t>( max_raw + 0.5f );
                        if ( max_sc <= bsc_p[v] )
                            return;
                        const float jac = affinity( u, v );
                        const float raw_sc = ( base_v + jac * 32.0f ) * isd;
                        const uint32_t sc =
                            ( raw_sc >= 4294967040.0f )
                                ? std::numeric_limits<uint32_t>::max()
                                : static_cast<uint32_t>( raw_sc + 0.5f );
                        if ( sc > bsc_p[v] ) {
                            bsc_p[v] = sc;
                            pq.push( { sc, v } );
                        }
                    };

                    for ( intT k = rptr[u]; k < rptr[u + 1]; ++k ) {
                        const size_t c = static_cast<size_t>( cind[k] );
                        if ( is_sq && c < N )
                            relax_nbr( static_cast<uint32_t>( c ), 2U );

                        if ( AT_opt && !is_hub_col.test( c ) && !vis_col[c] ) {
                            vis_col[c] = 1;
                            const size_t s_c = AT_opt->row_ptr[c];
                            const size_t e_c = AT_opt->row_ptr[c + 1];
                            const size_t lim_c = std::min( e_c, s_c + 64 );
                            for ( size_t idx = s_c; idx < lim_c; ++idx )
                                relax_nbr( static_cast<uint32_t>( AT_opt->col_ind[idx] ), 1U );
                        }
                    }
                }
            }
        }

        template <size_t K_CAP, typename DataT, typename intT>
        inline void la_affinity_order( const CSR<DataT, intT>& A,
                                       const CSR<uint8_t, size_t>* AT_opt,
                                       const std::vector<size_t>& rdeg,
                                       const Bitset& is_hub_row,
                                       const Bitset& is_hub_col,
                                       const std::vector<BottomKSketch<K_CAP>>& sk,
                                       size_t K,
                                       std::vector<size_t>& perm ) {
            const size_t K_eff = std::min<size_t>( K, K_CAP );
            la_affinity_order_fn(
                A,
                AT_opt,
                rdeg,
                is_hub_row,
                is_hub_col,
                [&]( uint32_t u, uint32_t v ) noexcept -> float {
                    return bottomk_jaccard( sk[u], sk[v], K_eff );
                },
                perm );
        }

        struct FmColCnt {
            uint32_t c0 = 0;
            uint32_t c1 = 0;
        };

        template <typename DataT, typename intT, typename AffinityFn>
        inline void refine_bisection_fm_fn( const CSR<DataT, intT>& A,
                                            const CSR<uint8_t, size_t>* AT_opt,
                                            const std::vector<size_t>& rdeg,
                                            const Bitset& is_hub_col,
                                            AffinityFn&& affinity,
                                            std::vector<size_t>& perm,
                                            size_t l,
                                            size_t r,
                                            size_t fm_passes,
                                            double max_imbal_frac,
                                            int32_t max_bal_penalty,
                                            bool strict_nnz_balance,
                                            std::vector<int8_t>& side,
                                            std::vector<FmColCnt>& col_cnt,
                                            std::vector<uint32_t>& touched_cols,
                                            int inner_threads = 1 ) {
            const size_t n_sub = r - l;
            if ( n_sub < 4 || fm_passes == 0 )
                return;
            const size_t m = l + n_sub / 2;
            const size_t N = static_cast<size_t>( A.rows );
            const bool is_sq = ( N == static_cast<size_t>( A.cols ) );
            const intT* rptr = A.row_ptr.data();
            const intT* cind = A.col_ind.data();
            int8_t* side_p = side.data();
            FmColCnt* cc_p = col_cnt.data();
            constexpr uint32_t HUB_MARK = std::numeric_limits<uint32_t>::max();

            int64_t W0 = 0, W1 = 0;
            for ( size_t i = l; i < m; ++i ) {
                uint32_t u = static_cast<uint32_t>( perm[i] );
                side_p[u] = 0;
                W0 += static_cast<int64_t>( rdeg[u] );
            }
            for ( size_t i = m; i < r; ++i ) {
                uint32_t u = static_cast<uint32_t>( perm[i] );
                side_p[u] = 1;
                W1 += static_cast<int64_t>( rdeg[u] );
            }
            const int64_t W_tot = W0 + W1;
            if ( W_tot == 0 ) {
                for ( size_t i = l; i < r; ++i )
                    side_p[perm[i]] = -1;
                return;
            }

            touched_cols.clear();
            for ( size_t i = l; i < r; ++i ) {
                const uint32_t u = static_cast<uint32_t>( perm[i] );
                const int8_t s_u = side_p[u];
                const intT ks = rptr[u];
                const intT ke = rptr[u + 1];
                for ( intT k = ks; k < ke; ++k ) {
                    const uint32_t c = static_cast<uint32_t>( cind[k] );
                    FmColCnt& cc = cc_p[c];
                    if ( cc.c0 == HUB_MARK )
                        continue;
                    if ( ( cc.c0 | cc.c1 ) == 0U )
                        touched_cols.push_back( c );
                    if ( s_u == 0 )
                        ++cc.c0;
                    else
                        ++cc.c1;
                }
            }

            auto compute_gain = [&]( uint32_t u ) noexcept -> int32_t {
                const int8_t s_u = side_p[u];
                int32_t gain = 0;
                const intT ks = rptr[u];
                const intT ke = rptr[u + 1];
                if ( s_u == 0 ) {
                    for ( intT k = ks; k < ke; ++k ) {
                        if ( k + 8 < ke ) {
                            const uint32_t cp = static_cast<uint32_t>( cind[k + 8] );
                            __builtin_prefetch( &cc_p[cp], 0, 1 );
                        }
                        const uint32_t c = static_cast<uint32_t>( cind[k] );
                        if ( is_sq && c < N ) {
                            const int8_t s_c = side_p[c];
                            if ( s_c >= 0 && c != u )
                                gain += ( s_c != 0 ) ? 1 : -1;
                        }
                        const FmColCnt cc = cc_p[c];
                        if ( cc.c0 == HUB_MARK )
                            continue;
                        if ( cc.c0 == 1U && cc.c1 > 0U )
                            gain += 1;
                        else if ( cc.c0 > 1U && cc.c1 == 0U )
                            gain -= 1;
                    }
                } else {
                    for ( intT k = ks; k < ke; ++k ) {
                        if ( k + 8 < ke ) {
                            const uint32_t cp = static_cast<uint32_t>( cind[k + 8] );
                            __builtin_prefetch( &cc_p[cp], 0, 1 );
                        }
                        const uint32_t c = static_cast<uint32_t>( cind[k] );
                        if ( is_sq && c < N ) {
                            const int8_t s_c = side_p[c];
                            if ( s_c >= 0 && c != u )
                                gain += ( s_c != 1 ) ? 1 : -1;
                        }
                        const FmColCnt cc = cc_p[c];
                        if ( cc.c0 == HUB_MARK )
                            continue;
                        if ( cc.c1 == 1U && cc.c0 > 0U )
                            gain += 1;
                        else if ( cc.c1 > 1U && cc.c0 == 0U )
                            gain -= 1;
                    }
                }
                if ( is_sq && AT_opt && u < static_cast<uint32_t>( AT_opt->rows ) ) {
                    const size_t s_in = AT_opt->row_ptr[u];
                    const size_t e_in = std::min( AT_opt->row_ptr[u + 1], s_in + 128 );
                    for ( size_t k = s_in; k < e_in; ++k ) {
                        const uint32_t w = static_cast<uint32_t>( AT_opt->col_ind[k] );
                        if ( w < N && w != u ) {
                            const int8_t s_w = side_p[w];
                            if ( s_w >= 0 )
                                gain += ( s_w != s_u ) ? 1 : -1;
                        }
                    }
                }
                return gain;
            };

            auto update_vertex_side = [&]( uint32_t u, int8_t new_s ) noexcept {
                side_p[u] = new_s;
                const intT ks = rptr[u];
                const intT ke = rptr[u + 1];
                if ( new_s == 1 ) {
                    for ( intT k = ks; k < ke; ++k ) {
                        FmColCnt& cc = cc_p[static_cast<uint32_t>( cind[k] )];
                        if ( cc.c0 == HUB_MARK )
                            continue;
                        if ( cc.c0 > 0U )
                            --cc.c0;
                        ++cc.c1;
                    }
                } else {
                    for ( intT k = ks; k < ke; ++k ) {
                        FmColCnt& cc = cc_p[static_cast<uint32_t>( cind[k] )];
                        if ( cc.c0 == HUB_MARK )
                            continue;
                        if ( cc.c1 > 0U )
                            --cc.c1;
                        ++cc.c0;
                    }
                }
            };

            struct Cand {
                int32_t gain;
                uint32_t pos;
                uint32_t u;
                int64_t deg;
            };
            std::vector<Cand> c0, c1;
            c0.reserve( m - l );
            c1.reserve( r - m );
            std::vector<int32_t> gains_buf;
            const bool use_par_scan = ( inner_threads > 1 && n_sub >= 4096 );
            if ( use_par_scan )
                gains_buf.resize( n_sub );

            // Per-level tolerance derived from part_eps: eps_l = (1 + eps)^(1/L) - 1
            const int64_t max_imbal = std::max<int64_t>(
                32, static_cast<int64_t>( max_imbal_frac * static_cast<double>( W_tot ) ) );
            const bool allow_equilibration = strict_nnz_balance || ( max_bal_penalty >= 0 );
            const int32_t phase_a_bal_floor =
                strict_nnz_balance
                    ? -4
                    : ( allow_equilibration ? -std::min<int32_t>( 4, max_bal_penalty ) : 1 );

            // Phase A: Live-gain FM refinement passes
            for ( size_t pass = 0; pass < fm_passes; ++pass ) {
                c0.clear();
                c1.clear();
                if ( use_par_scan ) {
#pragma omp parallel for schedule( dynamic, 256 ) num_threads( inner_threads )
                    for ( size_t idx = 0; idx < n_sub; ++idx ) {
                        const uint32_t u = static_cast<uint32_t>( perm[l + idx] );
                        gains_buf[idx] = ( rdeg[u] == 0 ) ? -1000000 : compute_gain( u );
                    }
                    for ( size_t i = l; i < m; ++i ) {
                        const int32_t g = gains_buf[i - l];
                        if ( g >= -2 ) {
                            const uint32_t u = static_cast<uint32_t>( perm[i] );
                            c0.push_back( { g, static_cast<uint32_t>( i ), u,
                                            static_cast<int64_t>( rdeg[u] ) } );
                        }
                    }
                    for ( size_t i = m; i < r; ++i ) {
                        const int32_t g = gains_buf[i - l];
                        if ( g >= -2 ) {
                            const uint32_t v = static_cast<uint32_t>( perm[i] );
                            c1.push_back( { g, static_cast<uint32_t>( i ), v,
                                            static_cast<int64_t>( rdeg[v] ) } );
                        }
                    }
                } else {
                    for ( size_t i = l; i < m; ++i ) {
                        uint32_t u = static_cast<uint32_t>( perm[i] );
                        if ( rdeg[u] == 0 )
                            continue;
                        int32_t g = compute_gain( u );
                        if ( g >= -2 )
                            c0.push_back(
                                { g, static_cast<uint32_t>( i ), u, static_cast<int64_t>( rdeg[u] ) } );
                    }
                    for ( size_t i = m; i < r; ++i ) {
                        uint32_t v = static_cast<uint32_t>( perm[i] );
                        if ( rdeg[v] == 0 )
                            continue;
                        int32_t g = compute_gain( v );
                        if ( g >= -2 )
                            c1.push_back(
                                { g, static_cast<uint32_t>( i ), v, static_cast<int64_t>( rdeg[v] ) } );
                    }
                }
                if ( c0.empty() || c1.empty() )
                    break;

                auto cmp_gain = []( const Cand& a, const Cand& b ) {
                    if ( a.gain != b.gain )
                        return a.gain > b.gain;
                    return a.deg < b.deg;
                };
                std::sort( c0.begin(), c0.end(), cmp_gain );
                std::sort( c1.begin(), c1.end(), cmp_gain );

                size_t i0 = 0, i1 = 0;
                size_t swaps_done = 0;
                while ( i0 < c0.size() && i1 < c1.size() ) {
                    if ( c0[i0].gain + c1[i1].gain <= 0 &&
                         ( !allow_equilibration || std::abs( W0 - W1 ) <= max_imbal ) )
                        break;

                    const uint32_t u = c0[i0].u;
                    const uint32_t v = c1[i1].u;
                    const int64_t du = c0[i0].deg;
                    const int64_t dv = c1[i1].deg;
                    const int64_t cur_diff = std::abs( W0 - W1 );
                    const int64_t new_diff =
                        std::abs( ( W0 - du + dv ) - ( W1 - dv + du ) );

                    if ( new_diff > max_imbal && new_diff > cur_diff ) {
                        if ( W0 > W1 ) {
                            if ( du <= dv )
                                ++i0;
                            else
                                ++i1;
                        } else {
                            if ( dv <= du )
                                ++i1;
                            else
                                ++i0;
                        }
                        continue;
                    }

                    const int32_t live_gu = compute_gain( u );
                    const int32_t live_gv = compute_gain( v );
                    const float jac = affinity( u, v );
                    const int32_t pair_ov = static_cast<int32_t>( std::min<float>(
                        static_cast<float>( std::min( du, dv ) ),
                        std::round( jac * static_cast<float>( du + dv ) / ( 1.0f + jac ) ) ) );
                    const int32_t net_gain = live_gu + live_gv - pair_ov;

                    if ( net_gain > 0 ||
                         ( allow_equilibration && cur_diff > max_imbal &&
                           new_diff < cur_diff && net_gain >= phase_a_bal_floor ) ) {
                        update_vertex_side( u, 1 );
                        update_vertex_side( v, 0 );
                        W0 = W0 - du + dv;
                        W1 = W1 - dv + du;
                        std::swap( perm[c0[i0].pos], perm[c1[i1].pos] );
                        ++swaps_done;
                    }
                    ++i0;
                    ++i1;
                }
                if ( swaps_done == 0 )
                    break;
            }

            // Phase B: Cut-guarded nonzero equilibration (Algorithm 2).
            if ( allow_equilibration && std::abs( W0 - W1 ) > max_imbal ) {
                c0.clear();
                c1.clear();
                if ( use_par_scan ) {
#pragma omp parallel for schedule( dynamic, 256 ) num_threads( inner_threads )
                    for ( size_t idx = 0; idx < n_sub; ++idx ) {
                        const uint32_t u = static_cast<uint32_t>( perm[l + idx] );
                        gains_buf[idx] = compute_gain( u );
                    }
                    for ( size_t i = l; i < m; ++i ) {
                        uint32_t u = static_cast<uint32_t>( perm[i] );
                        c0.push_back( { gains_buf[i - l], static_cast<uint32_t>( i ), u,
                                        static_cast<int64_t>( rdeg[u] ) } );
                    }
                    for ( size_t i = m; i < r; ++i ) {
                        uint32_t v = static_cast<uint32_t>( perm[i] );
                        c1.push_back( { gains_buf[i - l], static_cast<uint32_t>( i ), v,
                                        static_cast<int64_t>( rdeg[v] ) } );
                    }
                } else {
                    for ( size_t i = l; i < m; ++i ) {
                        uint32_t u = static_cast<uint32_t>( perm[i] );
                        c0.push_back( { compute_gain( u ),
                                        static_cast<uint32_t>( i ),
                                        u,
                                        static_cast<int64_t>( rdeg[u] ) } );
                    }
                    for ( size_t i = m; i < r; ++i ) {
                        uint32_t v = static_cast<uint32_t>( perm[i] );
                        c1.push_back( { compute_gain( v ),
                                        static_cast<uint32_t>( i ),
                                        v,
                                        static_cast<int64_t>( rdeg[v] ) } );
                    }
                }

                auto deg_desc = []( const Cand& a, const Cand& b ) {
                    if ( a.deg != b.deg )
                        return a.deg > b.deg;
                    return a.gain > b.gain;
                };
                auto deg_asc = []( const Cand& a, const Cand& b ) {
                    if ( a.deg != b.deg )
                        return a.deg < b.deg;
                    return a.gain > b.gain;
                };

                const int n_tiers = strict_nnz_balance ? 2 : 1;
                const int32_t guard_min_g = -std::max<int32_t>( 0, max_bal_penalty );

                for ( int tol_tier = 0;
                      tol_tier < n_tiers && std::abs( W0 - W1 ) > max_imbal;
                      ++tol_tier ) {
                    const int32_t min_g = ( tol_tier == 0 ) ? guard_min_g : -100000;
                    std::vector<Cand>& heavy = ( W0 > W1 ) ? c0 : c1;
                    std::vector<Cand>& light = ( W0 > W1 ) ? c1 : c0;
                    const int8_t heavy_new_side = ( W0 > W1 ) ? 1 : 0;
                    const int8_t light_new_side = ( W0 > W1 ) ? 0 : 1;

                    std::sort( heavy.begin(), heavy.end(), deg_desc );
                    std::sort( light.begin(), light.end(), deg_asc );

                    size_t ph = 0, pl = 0;
                    while ( std::abs( W0 - W1 ) > max_imbal && ph < heavy.size() &&
                            pl < light.size() ) {
                        if ( heavy[ph].gain < min_g ) {
                            ++ph;
                            continue;
                        }
                        if ( light[pl].gain < min_g ) {
                            ++pl;
                            continue;
                        }
                        const int64_t dh = heavy[ph].deg;
                        const int64_t dl = light[pl].deg;
                        if ( dh <= dl )
                            break;

                        const int64_t gap = std::abs( W0 - W1 );
                        const int64_t delta = 2 * ( dh - dl );
                        if ( delta > gap + max_imbal ) {
                            ++ph;
                            continue;
                        }

                        // Verify live combined cut loss before committing swap
                        if ( tol_tier == 0 ) {
                            const int32_t live_gh = compute_gain( heavy[ph].u );
                            const int32_t live_gl = compute_gain( light[pl].u );
                            if ( live_gh < min_g || live_gl < min_g ||
                                 ( live_gh + live_gl ) < min_g ) {
                                heavy[ph].gain = live_gh;
                                light[pl].gain = live_gl;
                                if ( live_gh < min_g )
                                    ++ph;
                                else if ( live_gl < min_g )
                                    ++pl;
                                else
                                    ++ph;
                                continue;
                            }
                        }

                        update_vertex_side( heavy[ph].u, heavy_new_side );
                        update_vertex_side( light[pl].u, light_new_side );
                        if ( W0 > W1 ) {
                            W0 -= ( dh - dl );
                            W1 += ( dh - dl );
                        } else {
                            W1 -= ( dh - dl );
                            W0 += ( dh - dl );
                        }
                        std::swap( perm[heavy[ph].pos], perm[light[pl].pos] );
                        heavy[ph].gain = -200000;
                        light[pl].gain = -200000;
                        ++ph;
                        ++pl;
                    }
                }
            }

            for ( uint32_t c : touched_cols ) {
                cc_p[c].c0 = 0;
                cc_p[c].c1 = 0;
            }
            for ( size_t i = l; i < r; ++i )
                side_p[perm[i]] = -1;
            (void)is_hub_col;
        }

        template <typename DataT, typename intT, typename AffinityFn>
        inline void dyadic_partition_order_fn( const CSR<DataT, intT>& A,
                                               const CSR<uint8_t, size_t>* AT_opt,
                                               const std::vector<size_t>& rdeg,
                                               const Bitset& is_hub_row,
                                               const Bitset& is_hub_col,
                                               AffinityFn&& affinity,
                                               size_t levels,
                                               size_t fm_passes,
                                               double part_eps,
                                               int32_t max_bal_penalty,
                                               bool strict_nnz_balance,
                                               std::vector<size_t>& perm ) {
            const size_t N = static_cast<size_t>( A.rows );
            const size_t M = static_cast<size_t>( A.cols );
            if ( N < 4 ) {
                perm.resize( N );
                std::iota( perm.begin(), perm.end(), 0U );
                return;
            }

            la_affinity_order_fn(
                A, AT_opt, rdeg, is_hub_row, is_hub_col, affinity, perm );

            std::vector<size_t> active_rows, zero_rows;
            active_rows.reserve( N );
            for ( size_t u : perm ) {
                if ( rdeg[u] == 0 )
                    zero_rows.push_back( u );
                else
                    active_rows.push_back( u );
            }
            if ( !zero_rows.empty() && !active_rows.empty() ) {
                size_t a_idx = 0, z_idx = 0;
                for ( size_t i = 0; i < N; ++i ) {
                    if ( z_idx < zero_rows.size() &&
                         ( i * zero_rows.size() ) / N >= z_idx ) {
                        perm[i] = zero_rows[z_idx++];
                    } else if ( a_idx < active_rows.size() ) {
                        perm[i] = active_rows[a_idx++];
                    } else {
                        perm[i] = zero_rows[z_idx++];
                    }
                }
            }

            if ( levels == 0 || fm_passes == 0 )
                return;

            const size_t max_levels = std::clamp<size_t>( levels, 1, 24 );
            const double eps_clamped = std::max( 0.0, part_eps );
            const double eps_level =
                std::pow( 1.0 + eps_clamped, 1.0 / static_cast<double>( max_levels ) ) - 1.0;

            const int max_P = active_threads( N, A.col_ind.size() );
            constexpr uint32_t HUB_MARK = std::numeric_limits<uint32_t>::max();
            auto init_col_cnt = [&]( std::vector<FmColCnt>& cc ) {
                cc.assign( M, FmColCnt{ 0U, 0U } );
                for ( size_t c = 0; c < M; ++c ) {
                    if ( is_hub_col.test( c ) )
                        cc[c].c0 = HUB_MARK;
                }
            };

            // Top levels where n_sub < max_P: run subproblems with inner OpenMP parallelism
            // on candidate gain scans so all cores stay saturated at lv = 0, 1, 2!
            size_t par_start_lv = 0;
            {
                std::vector<int8_t> side( N, -1 );
                std::vector<FmColCnt> col_cnt;
                init_col_cnt( col_cnt );
                std::vector<uint32_t> touched;
                touched.reserve( std::min<size_t>( M, 65536 ) );
                for ( ; par_start_lv < max_levels; ++par_start_lv ) {
                    const size_t n_sub = 1ULL << par_start_lv;
                    if ( N / n_sub < 4 ) {
                        par_start_lv = max_levels;
                        break;
                    }
                    if ( static_cast<int>( n_sub ) >= max_P )
                        break;
                    for ( size_t b_idx = 0; b_idx < n_sub; ++b_idx ) {
                        const size_t l = ( N * b_idx ) / n_sub;
                        const size_t r = ( N * ( b_idx + 1 ) ) / n_sub;
                        refine_bisection_fm_fn( A,
                                                AT_opt,
                                                rdeg,
                                                is_hub_col,
                                                affinity,
                                                perm,
                                                l,
                                                r,
                                                fm_passes,
                                                eps_level,
                                                max_bal_penalty,
                                                strict_nnz_balance,
                                                side,
                                                col_cnt,
                                                touched,
                                                max_P );
                    }
                }
            }

            // Deeper levels where n_sub >= max_P: allocate per-thread workspace ONCE across all levels
            if ( par_start_lv < max_levels ) {
#pragma omp parallel num_threads( max_P )
                {
                    std::vector<int8_t> side( N, -1 );
                    std::vector<FmColCnt> col_cnt;
                    init_col_cnt( col_cnt );
                    std::vector<uint32_t> touched;
                    touched.reserve( std::min<size_t>( M, 16384 ) );

                    for ( size_t lv = par_start_lv; lv < max_levels; ++lv ) {
                        const size_t n_sub = 1ULL << lv;
                        if ( N / n_sub < 4 )
                            break;
#pragma omp for schedule( dynamic, 1 )
                        for ( size_t b_idx = 0; b_idx < n_sub; ++b_idx ) {
                            const size_t l = ( N * b_idx ) / n_sub;
                            const size_t r = ( N * ( b_idx + 1 ) ) / n_sub;
                            refine_bisection_fm_fn( A,
                                                    AT_opt,
                                                    rdeg,
                                                    is_hub_col,
                                                    affinity,
                                                    perm,
                                                    l,
                                                    r,
                                                    fm_passes,
                                                    eps_level,
                                                    max_bal_penalty,
                                                    strict_nnz_balance,
                                                    side,
                                                    col_cnt,
                                                    touched,
                                                    1 );
                        }
                    }
                }
            }
        }

        template <size_t K_CAP, typename DataT, typename intT>
        inline void dyadic_partition_order( const CSR<DataT, intT>& A,
                                            const CSR<uint8_t, size_t>* AT_opt,
                                            const std::vector<size_t>& rdeg,
                                            const Bitset& is_hub_row,
                                            const Bitset& is_hub_col,
                                            const std::vector<BottomKSketch<K_CAP>>& sk,
                                            size_t K,
                                            size_t levels,
                                            size_t fm_passes,
                                            double part_eps,
                                            int32_t max_bal_penalty,
                                            bool strict_nnz_balance,
                                            std::vector<size_t>& perm ) {
            const size_t K_eff = std::min<size_t>( K, K_CAP );
            dyadic_partition_order_fn(
                A,
                AT_opt,
                rdeg,
                is_hub_row,
                is_hub_col,
                [&]( uint32_t u, uint32_t v ) noexcept -> float {
                    return bottomk_jaccard( sk[u], sk[v], K_eff );
                },
                levels,
                fm_passes,
                part_eps,
                max_bal_penalty,
                strict_nnz_balance,
                perm );
        }

        template <typename DataT, typename intT>
        inline void align_columns_to_blocks( const CSR<DataT, intT>& A,
                                             const std::vector<size_t>& cdeg,
                                             const std::vector<size_t>& row_perm,
                                             size_t levels,
                                             std::vector<uint32_t>& col_perm,
                                             std::vector<uint32_t>& col_perm_inv ) {
            const size_t N = static_cast<size_t>( A.rows );
            const size_t M = static_cast<size_t>( A.cols );
            col_perm.resize( M );
            col_perm_inv.resize( M );
            if ( M == 0 )
                return;

            const size_t K_blk =
                std::min<size_t>( 1ULL << std::clamp<size_t>( levels, 1, 6 ),
                                  std::max<size_t>( 2, std::min( N, M ) / 4 ) );
            std::vector<uint32_t> row_blk( N );
            for ( size_t b_idx = 0; b_idx < K_blk; ++b_idx ) {
                const size_t l = ( N * b_idx ) / K_blk;
                const size_t r = ( N * ( b_idx + 1 ) ) / K_blk;
                for ( size_t i = l; i < r; ++i )
                    row_blk[row_perm[i]] = static_cast<uint32_t>( b_idx );
            }

            std::vector<uint32_t> col_blk_pins( M * K_blk, 0 );
            for ( size_t r = 0; r < N; ++r ) {
                const uint32_t rb = row_blk[r];
                for ( intT k = A.row_ptr[r]; k < A.row_ptr[r + 1]; ++k ) {
                    const size_t c = static_cast<size_t>( A.col_ind[k] );
                    ++col_blk_pins[c * K_blk + rb];
                }
            }

            struct ColPref {
                uint32_t c;
                int32_t margin;
                uint32_t best_b;
            };
            std::vector<ColPref> prefs( M );
            const int P = active_threads( M, M * K_blk );
#pragma omp parallel for schedule( static ) num_threads( P )
            for ( size_t c = 0; c < M; ++c ) {
                const uint32_t* counts = &col_blk_pins[c * K_blk];
                uint32_t best_b = 0, best_v = 0, sec_v = 0;
                for ( size_t b_idx = 0; b_idx < K_blk; ++b_idx ) {
                    uint32_t v = counts[b_idx];
                    if ( v > best_v ) {
                        sec_v = best_v;
                        best_v = v;
                        best_b = static_cast<uint32_t>( b_idx );
                    } else if ( v > sec_v ) {
                        sec_v = v;
                    }
                }
                prefs[c] = { static_cast<uint32_t>( c ),
                             static_cast<int32_t>( best_v - sec_v ),
                             best_b };
            }

            std::sort( prefs.begin(), prefs.end(), []( const ColPref& a, const ColPref& b ) {
                return a.margin > b.margin;
            } );

            std::vector<size_t> blk_cap( K_blk ), blk_used( K_blk, 0 );
            std::vector<std::vector<uint32_t>> blk_cols( K_blk );
            for ( size_t b_idx = 0; b_idx < K_blk; ++b_idx ) {
                const size_t l = ( M * b_idx ) / K_blk;
                const size_t r = ( M * ( b_idx + 1 ) ) / K_blk;
                blk_cap[b_idx] = r - l;
                blk_cols[b_idx].reserve( r - l );
            }

            for ( const auto& pr : prefs ) {
                const uint32_t c = pr.c;
                const uint32_t* counts = &col_blk_pins[c * K_blk];
                size_t chosen = K_blk;
                uint32_t best_v = 0;
                for ( size_t b_idx = 0; b_idx < K_blk; ++b_idx ) {
                    if ( blk_used[b_idx] < blk_cap[b_idx] &&
                         ( chosen == K_blk || counts[b_idx] > best_v ) ) {
                        best_v = counts[b_idx];
                        chosen = b_idx;
                    }
                }
                if ( chosen == K_blk ) {
                    for ( size_t b_idx = 0; b_idx < K_blk; ++b_idx )
                        if ( blk_used[b_idx] < blk_cap[b_idx] ) {
                            chosen = b_idx;
                            break;
                        }
                }
                ++blk_used[chosen];
                blk_cols[chosen].push_back( c );
            }

            size_t out_c = 0;
            for ( size_t b_idx = 0; b_idx < K_blk; ++b_idx ) {
                std::sort( blk_cols[b_idx].begin(),
                           blk_cols[b_idx].end(),
                           [&]( uint32_t a, uint32_t b_col ) {
                               return cdeg[a] < cdeg[b_col];
                           } );
                for ( uint32_t c : blk_cols[b_idx] )
                    col_perm[out_c++] = c;
            }

#pragma omp parallel for schedule( static ) num_threads( P )
            for ( size_t j = 0; j < M; ++j )
                col_perm_inv[col_perm[j]] = static_cast<uint32_t>( j );
        }

        // Exact structural symmetry verification in O(N + nnz) time with ZERO transpose
        // allocation and ZERO per-edge binary searches:
        //   For sorted CSR, columns are partitioned into P disjoint contiguous ranges
        //   [c_lo, c_hi). Each thread maintains a private cursor cur[c] into the lower
        //   triangle of row c in [c_lo, c_hi) and sweeps r = 0..N-1 in ascending order:
        //   every upper-triangle edge (r, c) with c in [c_lo, c_hi) MUST match the exact
        //   next lower-triangle entry col_ind[cur[c]++] == r. Falls back cleanly if any
        //   row is unsorted.
        template <typename DataT, typename intT>
        inline bool is_structurally_symmetric_exact( const CSR<DataT, intT>& A ) {
            if ( A.rows != A.cols )
                return false;
            const size_t N = static_cast<size_t>( A.rows );
            const size_t nnz = A.col_ind.size();
            if ( N == 0 || nnz == 0 )
                return true;

            const int P = active_threads( N, nnz );
            const intT* rptr = A.row_ptr.data();
            const intT* cind = A.col_ind.data();

            // 1) Fast parallel strict-sortedness check + upper/lower count
            std::atomic<bool> all_sorted{ true };
            size_t upper_cnt = 0, lower_cnt = 0;
#pragma omp parallel num_threads( P ) reduction( + : upper_cnt, lower_cnt )
            {
                const int tid = omp_get_thread_num();
                size_t rs, re;
                equal_nnz_range( A.row_ptr, N, nnz, tid, P, rs, re );
                for ( size_t r = rs; r < re; ++r ) {
                    if ( !all_sorted.load( std::memory_order_relaxed ) )
                        break;
                    const intT ks = rptr[r];
                    const intT ke = rptr[r + 1];
                    intT prev = -1;
                    for ( intT k = ks; k < ke; ++k ) {
                        const intT c = cind[k];
                        if ( c <= prev ) {
                            all_sorted.store( false, std::memory_order_relaxed );
                            break;
                        }
                        prev = c;
                        if ( static_cast<size_t>( c ) > r )
                            ++upper_cnt;
                        else if ( static_cast<size_t>( c ) < r )
                            ++lower_cnt;
                    }
                }
            }

            if ( all_sorted.load( std::memory_order_relaxed ) ) {
                if ( upper_cnt != lower_cnt )
                    return false;
                std::atomic<bool> ok{ true };
#pragma omp parallel num_threads( P )
                {
                    const int tid = omp_get_thread_num();
                    const size_t c_lo = ( N * static_cast<size_t>( tid ) ) / static_cast<size_t>( P );
                    const size_t c_hi = ( N * static_cast<size_t>( tid + 1 ) ) / static_cast<size_t>( P );
                    const size_t c_len = c_hi - c_lo;
                    std::vector<intT> cur( c_len );
                    for ( size_t i = 0; i < c_len; ++i )
                        cur[i] = rptr[c_lo + i];

                    const intT c_lo_i = static_cast<intT>( c_lo );
                    const intT c_hi_i = static_cast<intT>( c_hi );
                    intT* cur_p = cur.data();

                    // Sweep r = 0 .. c_hi - 1: any upper edge (r, c) with c in [c_lo, c_hi) has r < c < c_hi
                    for ( size_t r = 0; r < c_hi; ++r ) {
                        if ( !ok.load( std::memory_order_relaxed ) )
                            break;
                        const intT ks = rptr[r];
                        const intT ke = rptr[r + 1];
                        if ( ks == ke )
                            continue;
                        const intT min_c = std::max<intT>( c_lo_i, static_cast<intT>( r + 1 ) );
                        if ( cind[ke - 1] < min_c || cind[ks] >= c_hi_i )
                            continue;
                        const intT* beg = cind + ks;
                        const intT* end = cind + ke;
                        const intT* it = ( *beg >= min_c ) ? beg : std::lower_bound( beg, end, min_c );
                        const intT r_i = static_cast<intT>( r );
                        for ( ; it < end; ++it ) {
                            const intT c = *it;
                            if ( c >= c_hi_i )
                                break;
                            const size_t off = static_cast<size_t>( c - c_lo_i );
                            const intT p = cur_p[off];
                            if ( p >= rptr[static_cast<size_t>( c ) + 1] || cind[p] != r_i ) {
                                ok.store( false, std::memory_order_relaxed );
                                break;
                            }
                            cur_p[off] = p + 1;
                        }
                    }

                    // Verify every column c in [c_lo, c_hi) had ALL its lower-triangle entries matched
                    if ( ok.load( std::memory_order_relaxed ) ) {
                        for ( size_t i = 0; i < c_len; ++i ) {
                            const size_t c = c_lo + i;
                            const intT p = cur_p[i];
                            if ( p < rptr[c + 1] && static_cast<size_t>( cind[p] ) < c ) {
                                ok.store( false, std::memory_order_relaxed );
                                break;
                            }
                        }
                    }
                }
                return ok.load( std::memory_order_relaxed );
            }

            // Fallback for unsorted/duplicate CSR rows
            std::vector<size_t> cdeg;
            col_degrees_streaming( A, cdeg );
            std::atomic<bool> ok{ true };
#pragma omp parallel for schedule( static ) num_threads( P )
            for ( size_t r = 0; r < N; ++r ) {
                if ( !ok.load( std::memory_order_relaxed ) )
                    continue;
                if ( static_cast<size_t>( rptr[r + 1] - rptr[r] ) != cdeg[r] )
                    ok.store( false, std::memory_order_relaxed );
            }
            if ( !ok.load( std::memory_order_relaxed ) )
                return false;

            CSR<uint8_t, size_t> AT;
            build_transpose_csr( A, cdeg, AT );
#pragma omp parallel num_threads( P )
            {
                const int tid = omp_get_thread_num();
                size_t rs, re;
                equal_nnz_range( A.row_ptr, N, nnz, tid, P, rs, re );
                std::vector<size_t> row_a;
                for ( size_t r = rs; r < re; ++r ) {
                    if ( !ok.load( std::memory_order_relaxed ) )
                        break;
                    const intT sa = rptr[r], ea = rptr[r + 1];
                    const size_t sb = AT.row_ptr[r], eb = AT.row_ptr[r + 1];
                    const size_t len = static_cast<size_t>( ea - sa );
                    if ( len != ( eb - sb ) ) {
                        ok.store( false, std::memory_order_relaxed );
                        break;
                    }
                    row_a.resize( len );
                    for ( size_t t = 0; t < len; ++t )
                        row_a[t] = static_cast<size_t>( cind[sa + static_cast<intT>( t )] );
                    std::sort( row_a.begin(), row_a.end() );
                    for ( size_t t = 0; t < len; ++t ) {
                        if ( row_a[t] != AT.col_ind[sb + t] ) {
                            ok.store( false, std::memory_order_relaxed );
                            break;
                        }
                    }
                }
            }
            return ok.load( std::memory_order_relaxed );
        }

        // Resolve effective PackMode when paired with SketchType::None or Sketch128Legacy.
        inline PackMode effective_pack_mode( const Params& p ) noexcept {
            if ( p.pack_mode == PackMode::BottomKBestFit ) {
                if ( p.sketch_type == SketchType::None )
                    return PackMode::None;
                if ( p.sketch_type == SketchType::Sketch128Legacy )
                    return PackMode::GuardedSPA;
            }
            return p.pack_mode;
        }

        template <typename DataT, typename intT>
        inline void run_selected_packer( const CSR<DataT, intT>& A,
                                         const Bitset& is_hub_col,
                                         const std::vector<uint32_t>& col_perm_inv,
                                         unsigned log2_b,
                                         const std::vector<size_t>& wave_perm,
                                         const Params& p,
                                         std::vector<size_t>& row_perm ) {
            const PackMode pm = effective_pack_mode( p );
            const bool frac = ( p.sketch_type != SketchType::BottomKUnweighted );
            switch ( pm ) {
            case PackMode::None:
                row_perm = wave_perm;
                return;
            case PackMode::GuardedSPA:
                guarded_pack_wavefront( A,
                                        is_hub_col,
                                        col_perm_inv,
                                        log2_b,
                                        wave_perm,
                                        p.b,
                                        p.lambda,
                                        p.W,
                                        row_perm );
                return;
            case PackMode::BottomKBestFit:
                best_fit_bottomk_pack( A,
                                       is_hub_col,
                                       col_perm_inv,
                                       log2_b,
                                       wave_perm,
                                       p.b,
                                       p.K,
                                       p.M_open,
                                       p.open_theta,
                                       p.seed,
                                       frac,
                                       p.score_by_jaccard,
                                       row_perm );
                return;
            case PackMode::ExactSPABestFit:
                best_fit_exact_spa_pack( A,
                                         is_hub_col,
                                         col_perm_inv,
                                         log2_b,
                                         wave_perm,
                                         p.b,
                                         p.M_open,
                                         p.open_theta,
                                         frac,
                                         p.score_by_jaccard,
                                         row_perm );
                return;
            }
        }

        inline void finalize_stats_metrics( Stats& st, size_t nnz, size_t b ) noexcept {
            const double denom_tile = static_cast<double>( b * b );
            st.psi = ( st.min_tile_blocks > 0 )
                         ? ( static_cast<double>( st.ntiles ) /
                             static_cast<double>( st.min_tile_blocks ) )
                         : 0.0;
            st.delta_hw = ( st.ntiles > 0 && denom_tile > 0.0 )
                              ? ( static_cast<double>( nnz ) /
                                  ( static_cast<double>( st.ntiles ) * denom_tile ) )
                              : 0.0;
            st.delta_max = ( st.min_tile_blocks > 0 && denom_tile > 0.0 )
                               ? ( static_cast<double>( nnz ) /
                                   ( static_cast<double>( st.min_tile_blocks ) * denom_tile ) )
                               : 0.0;
        }

    } // namespace detail

} // namespace club::halo

#include "club/halo_part_ml.hpp"

namespace club::halo {

    inline size_t effective_part_k( const Params& p ) noexcept {
        if ( p.part_k >= 2 )
            return p.part_k;
        if ( p.part_levels == 0 )
            return 1;
        return size_t{ 1 } << std::clamp<size_t>( p.part_levels, 1, 24 );
    }

    inline void check_params( const Params& p ) {
        expect( ( p.b == 4 || p.b == 8 || p.b == 16 ) );
        expect( p.K >= 1 && p.K <= 32 );
        expect( p.M_open >= 1 && p.M_open <= 64 );
        expect( p.open_theta >= 0.0 );
        expect( p.lambda >= 0.0 && p.lambda <= 1.0 );
        expect( p.W <= 128 );
        expect( p.hub_frac >= 0.0 && p.hub_frac <= 0.5 );
        expect( p.part_eps >= 0.0 );
    }

    inline unsigned log2_pow2( size_t b ) {
        expect( b == 4 || b == 8 || b == 16 );
        return detail::ilog2nz( b );
    }

    template <typename DataT, typename intT>
    inline void apply_row_perm( CSR<DataT, intT>& A, const std::vector<size_t>& P ) {
        const size_t N = static_cast<size_t>( A.rows );
        expect( P.size() == N );
        std::vector<intT> nrp( N + 1, 0 );
        for ( size_t i = 0; i < N; ++i )
            nrp[i + 1] = nrp[i] + ( A.row_ptr[P[i] + 1] - A.row_ptr[P[i]] );
        const size_t nnz = static_cast<size_t>( nrp[N] );
        std::vector<intT> nci( nnz );
        std::vector<DataT> nv;
        if ( !A.pattern_only )
            nv.resize( nnz );
        const int nthreads = detail::active_threads( N, nnz );
#pragma omp parallel num_threads( nthreads )
        {
            const int tid = omp_get_thread_num();
            size_t rs, re;
            detail::equal_nnz_range( nrp, N, nnz, tid, nthreads, rs, re );
            for ( size_t i = rs; i < re; ++i ) {
                intT s = A.row_ptr[P[i]], e = A.row_ptr[P[i] + 1], d = nrp[i];
                for ( intT k = s; k < e; ++k ) {
                    nci[d + ( k - s )] = A.col_ind[k];
                    if ( !A.pattern_only )
                        nv[d + ( k - s )] = A.values[k];
                }
            }
        }
        A.row_ptr = std::move( nrp );
        A.col_ind = std::move( nci );
        if ( !A.pattern_only )
            A.values = std::move( nv );
        A.nzcount.resize( N );
#pragma omp parallel for schedule( static ) num_threads( nthreads )
        for ( size_t i = 0; i < N; ++i )
            A.nzcount[i] = A.row_ptr[i + 1] - A.row_ptr[i];
    }

    template <typename DataT, typename intT>
    inline void apply_col_perm( CSR<DataT, intT>& A, const std::vector<size_t>& Q ) {
        const size_t M = static_cast<size_t>( A.cols );
        const size_t N = static_cast<size_t>( A.rows );
        const size_t nnz = A.col_ind.size();
        expect( Q.size() == M );
        std::vector<intT> inv( M );
        const int nthreads = detail::active_threads( N, nnz );
#pragma omp parallel for schedule( static ) num_threads( nthreads )
        for ( size_t j = 0; j < M; ++j )
            inv[Q[j]] = static_cast<intT>( j );

#pragma omp parallel num_threads( nthreads )
        {
            const int tid = omp_get_thread_num();
            size_t rs, re;
            detail::equal_nnz_range( A.row_ptr, N, nnz, tid, nthreads, rs, re );
            std::vector<std::pair<intT, DataT>> tmp;
            for ( size_t i = rs; i < re; ++i ) {
                intT s = A.row_ptr[i], e = A.row_ptr[i + 1];
                if ( e == s )
                    continue;
                if ( A.pattern_only ) {
                    for ( intT k = s; k < e; ++k )
                        A.col_ind[k] = inv[static_cast<size_t>( A.col_ind[k] )];
                    std::sort( A.col_ind.begin() + s, A.col_ind.begin() + e );
                } else {
                    tmp.clear();
                    tmp.reserve( static_cast<size_t>( e - s ) );
                    for ( intT k = s; k < e; ++k )
                        tmp.emplace_back( inv[static_cast<size_t>( A.col_ind[k] )],
                                           A.values[k] );
                    std::sort(
                        tmp.begin(), tmp.end(), []( const auto& a, const auto& b ) {
                            return a.first < b.first;
                        } );
                    for ( size_t t = 0; t < tmp.size(); ++t ) {
                        A.col_ind[s + static_cast<intT>( t )] = tmp[t].first;
                        A.values[s + static_cast<intT>( t )] = tmp[t].second;
                    }
                }
            }
        }
    }

    template <typename DataT, typename intT>
    void reorder_symmetric( CSR<DataT, intT>& A,
                            Params p = Params{},
                            std::vector<size_t>* out_perm = nullptr,
                            Stats* st = nullptr ) {
        check_params( p );
        const size_t N = static_cast<size_t>( A.rows );
        const size_t M = static_cast<size_t>( A.cols );
        const size_t nnz = A.col_ind.size();
        expect( N == M );
        LOG_INFO( "msg",
                  "HALO symmetric start",
                  "b",
                  p.b,
                  "K",
                  p.K,
                  "sketch",
                  sketch_type_name( p.sketch_type ),
                  "pack",
                  pack_mode_name( p.pack_mode ),
                  "part_mode",
                  p.partition_mode );

        const auto t_start = std::chrono::steady_clock::now();
        Stats loc;
        std::vector<size_t> P( N, 0 );

        if ( N > 0 ) {
            std::vector<size_t> rdeg;
            detail::row_degrees( A, rdeg );
            double mn, sd;
            detail::degree_stats( rdeg, mn, sd );
            const size_t tau = detail::compute_hub_tau( rdeg, mn, sd, p.hub_frac, 64 );

            Bitset is_hub( N );
            const int nthreads = detail::active_threads( N, nnz );
            if ( tau < std::numeric_limits<size_t>::max() ) {
#pragma omp parallel for schedule( static ) num_threads( nthreads )
                for ( size_t r = 0; r < N; ++r )
                    if ( rdeg[r] >= tau )
                        is_hub.set_atomic( r );
            }

            std::vector<size_t> P_wave;
            detail::dispatch_k_cap( p.K, [&]( auto k_cap_tag ) {
                constexpr size_t K_CAP = decltype( k_cap_tag )::value;
                const size_t K_eff = std::min<size_t>( p.K, K_CAP );

                const auto t_sk0 = std::chrono::steady_clock::now();
                std::vector<detail::BottomKSketch<K_CAP>> sk;
                std::vector<detail::Sketch128> sk128;

                if ( p.sketch_type == SketchType::BottomKFractional ||
                     p.sketch_type == SketchType::BottomKUnweighted ) {
                    const bool frac = ( p.sketch_type == SketchType::BottomKFractional );
                    detail::build_col_bottomk_sketches<K_CAP>(
                        A, is_hub, rdeg, p.seed, true, K_eff, frac, sk );
                } else if ( p.sketch_type == SketchType::Sketch128Legacy ) {
                    detail::build_row_sketches128(
                        A, is_hub, rdeg, p.seed, true, p.K, sk128 );
                }
                const auto t_sk1 = std::chrono::steady_clock::now();
                loc.sketch_ms = detail::elapsed_ms( t_sk0, t_sk1 );

                const auto t_w0 = std::chrono::steady_clock::now();
                if ( p.partition_mode ) {
                    const size_t k_eff = effective_part_k( p );
                    if ( p.multilevel_part && p.fm_passes > 0 && k_eff >= 2 ) {
                        if ( p.sketch_type == SketchType::None ) {
                            detail::ml::multilevel_partition_symmetric_fn(
                                A,
                                []( uint32_t, uint32_t ) noexcept -> float { return 0.0f; },
                                false,
                                k_eff,
                                p.part_eps,
                                p.seed,
                                P );
                        } else if ( p.sketch_type == SketchType::Sketch128Legacy ) {
                            detail::ml::multilevel_partition_symmetric_fn(
                                A,
                                [&]( uint32_t u, uint32_t v ) noexcept -> float {
                                    return static_cast<float>(
                                               detail::overlap128( sk128[u], sk128[v] ) ) *
                                           ( 1.0f / 16.0f );
                                },
                                true,
                                k_eff,
                                p.part_eps,
                                p.seed,
                                P );
                        } else {
                            detail::ml::multilevel_partition_symmetric_fn(
                                A,
                                [&]( uint32_t u, uint32_t v ) noexcept -> float {
                                    return detail::bottomk_jaccard( sk[u], sk[v], K_eff );
                                },
                                true,
                                k_eff,
                                p.part_eps,
                                p.seed,
                                P );
                        }
                    } else if ( p.sketch_type == SketchType::None ) {
                        detail::dyadic_partition_order_fn(
                            A,
                            static_cast<const CSR<uint8_t, size_t>*>( nullptr ),
                            rdeg,
                            is_hub,
                            is_hub,
                            []( uint32_t, uint32_t ) noexcept -> float { return 0.0f; },
                            p.part_levels,
                            p.fm_passes,
                            p.part_eps,
                            p.max_bal_penalty,
                            p.strict_nnz_balance,
                            P );
                    } else if ( p.sketch_type == SketchType::Sketch128Legacy ) {
                        detail::dyadic_partition_order_fn(
                            A,
                            static_cast<const CSR<uint8_t, size_t>*>( nullptr ),
                            rdeg,
                            is_hub,
                            is_hub,
                            [&]( uint32_t u, uint32_t v ) noexcept -> float {
                                return static_cast<float>(
                                           detail::overlap128( sk128[u], sk128[v] ) ) *
                                       ( 1.0f / 16.0f );
                            },
                            p.part_levels,
                            p.fm_passes,
                            p.part_eps,
                            p.max_bal_penalty,
                            p.strict_nnz_balance,
                            P );
                    } else {
                        detail::dyadic_partition_order<K_CAP>(
                            A,
                            static_cast<const CSR<uint8_t, size_t>*>( nullptr ),
                            rdeg,
                            is_hub,
                            is_hub,
                            sk,
                            K_eff,
                            p.part_levels,
                            p.fm_passes,
                            p.part_eps,
                            p.max_bal_penalty,
                            p.strict_nnz_balance,
                            P );
                    }
                } else {
                    if ( p.sketch_type == SketchType::None ) {
                        detail::la_wavefront_symmetric_fn(
                            A,
                            rdeg,
                            is_hub,
                            []( uint32_t, uint32_t ) noexcept -> float { return 0.0f; },
                            P_wave );
                    } else if ( p.sketch_type == SketchType::Sketch128Legacy ) {
                        detail::la_wavefront_symmetric_fn(
                            A,
                            rdeg,
                            is_hub,
                            [&]( uint32_t u, uint32_t v ) noexcept -> float {
                                return static_cast<float>(
                                           detail::overlap128( sk128[u], sk128[v] ) ) *
                                       ( 1.0f / 16.0f );
                            },
                            P_wave );
                    } else {
                        detail::la_wavefront_symmetric<K_CAP>(
                            A, rdeg, is_hub, sk, K_eff, P_wave );
                    }
                }
                const auto t_w1 = std::chrono::steady_clock::now();
                loc.wave_ms = detail::elapsed_ms( t_w0, t_w1 );
            } );

            std::vector<uint32_t> final_inv( N );
            bool have_ntiles = false;
            if ( p.partition_mode ) {
                const size_t n_parts = effective_part_k( p );
                const PackMode eff_pm = detail::effective_pack_mode( p );
                if ( p.part_leaf_pack && eff_pm != PackMode::None && p.b > 1 &&
                     N / std::min<size_t>( n_parts, N ) >= 2 * p.b ) {
                    const unsigned log2b = log2_pow2( p.b );
                    const bool frac = ( p.sketch_type != SketchType::BottomKUnweighted );
                    const auto t_p0 = std::chrono::steady_clock::now();
                    if ( p.multilevel_part ) {
                        // Multilevel bucket-sort leaves vertices scrambled inside each partition;
                        // run fast intra-partition RCM wavefront first so columns & rows align!
                        detail::local_intra_partition_wavefront( A, is_hub, n_parts, p.b, P );
                    }
                    std::vector<uint32_t> part_inv( N );
#pragma omp parallel for schedule( static ) num_threads( nthreads )
                    for ( size_t i = 0; i < N; ++i )
                        part_inv[P[i]] = static_cast<uint32_t>( i );
                    std::vector<size_t> P_leaf;
                    detail::best_fit_bottomk_pack_partitioned( A,
                                                               is_hub,
                                                               part_inv,
                                                               log2b,
                                                               P,
                                                               n_parts,
                                                               p.b,
                                                               p.K,
                                                               p.M_open,
                                                               p.open_theta,
                                                               p.seed,
                                                               frac,
                                                               p.score_by_jaccard,
                                                               P_leaf );
                    const auto t_p1 = std::chrono::steady_clock::now();
                    loc.pack_ms = detail::elapsed_ms( t_p0, t_p1 );
                    P = std::move( P_leaf );
                }
                // Algorithm finished; capture honest endtoend_ms before diagnostic stats.
                loc.endtoend_ms = detail::elapsed_ms( t_start, std::chrono::steady_clock::now() );
#pragma omp parallel for schedule( static ) num_threads( nthreads )
                for ( size_t i = 0; i < N; ++i )
                    final_inv[P[i]] = static_cast<uint32_t>( i );
            } else {
                const unsigned log2b = log2_pow2( p.b );
                const PackMode eff_pm = detail::effective_pack_mode( p );

                if ( eff_pm == PackMode::None ) {
                    P = std::move( P_wave );
                    loc.pack_ms = 0.0;
                    loc.endtoend_ms =
                        detail::elapsed_ms( t_start, std::chrono::steady_clock::now() );
#pragma omp parallel for schedule( static ) num_threads( nthreads )
                    for ( size_t i = 0; i < N; ++i )
                        final_inv[P[i]] = static_cast<uint32_t>( i );
                } else {
                    std::vector<uint32_t> wave_inv( N );
#pragma omp parallel for schedule( static ) num_threads( nthreads )
                    for ( size_t i = 0; i < N; ++i )
                        wave_inv[P_wave[i]] = static_cast<uint32_t>( i );

                    const auto t_p0 = std::chrono::steady_clock::now();
                    std::vector<size_t> P_pack;
                    detail::run_selected_packer(
                        A, is_hub, wave_inv, log2b, P_wave, p, P_pack );
                    const auto t_p1 = std::chrono::steady_clock::now();
                    loc.pack_ms = detail::elapsed_ms( t_p0, t_p1 );

                    if ( !p.precompress_tiles ) {
                        // Single-pass algorithm finished; capture honest endtoend_ms
                        // before post-hoc diagnostic block / lower-bound counting.
                        P = std::move( P_pack );
                        loc.endtoend_ms =
                            detail::elapsed_ms( t_start, std::chrono::steady_clock::now() );
#pragma omp parallel for schedule( static ) num_threads( nthreads )
                        for ( size_t i = 0; i < N; ++i )
                            final_inv[P[i]] = static_cast<uint32_t>( i );
                    } else {
                        std::vector<uint32_t> pack_inv( N );
#pragma omp parallel for schedule( static ) num_threads( nthreads )
                        for ( size_t i = 0; i < N; ++i )
                            pack_inv[P_pack[i]] = static_cast<uint32_t>( i );

                        // Internal guard decision IS part of endtoend_ms when enabled.
                        const auto [blocks_pack, blocks_wave] =
                            detail::count_blocks_perm_pair(
                                A, P_pack, pack_inv, P_wave, wave_inv, p.b );
                        loc.ntiles = blocks_pack;
                        P = std::move( P_pack );
                        final_inv = std::move( pack_inv );
                        if ( blocks_wave < loc.ntiles ) {
                            loc.ntiles = blocks_wave;
                            P = std::move( P_wave );
                            final_inv = std::move( wave_inv );
                        }
                        have_ntiles = true;
                        loc.endtoend_ms =
                            detail::elapsed_ms( t_start, std::chrono::steady_clock::now() );
                    }
                }
            }

            // Purely diagnostic metrics (excluded from endtoend_ms)
            if ( !have_ntiles )
                loc.ntiles = detail::count_blocks_perm( A, P, final_inv, p.b );
            const size_t n_hubs = is_hub.count();
            loc.tau_row = tau;
            loc.tau_col = tau;
            loc.n_hub_rows = n_hubs;
            loc.n_hub_cols = n_hubs;
            loc.n_core_rows = N - n_hubs;
            loc.n_core_cols = N - n_hubs;
            loc.min_tile_blocks = detail::count_min_tile_blocks( A, final_inv, p.b );
            loc.utopian_blocks = ( nnz + p.b * p.b - 1 ) / ( p.b * p.b );
            detail::finalize_stats_metrics( loc, nnz, p.b );
        } else {
            loc.endtoend_ms = detail::elapsed_ms( t_start, std::chrono::steady_clock::now() );
        }

        size_t nnz_after_sym = A.col_ind.size();
        if ( nnz_after_sym != nnz ) {
            LOG_WARN( "msg",
                      "HALO symmetric: nnz changed during reordering!",
                      "nnz_before",
                      nnz,
                      "nnz_after",
                      nnz_after_sym );
        }
        club::halo::apply_row_perm( A, P );
        club::halo::apply_col_perm( A, P );
        size_t nnz_after_sym2 = A.col_ind.size();
        if ( nnz_after_sym2 != nnz_after_sym ) {
            LOG_WARN( "msg",
                      "HALO symmetric: nnz changed during column permutation!",
                      "nnz_before",
                      nnz_after_sym,
                      "nnz_after",
                      nnz_after_sym2 );
        }
        if ( st )
            *st = loc;
        LOG_INFO( "msg", "HALO symmetric done", "blocks", loc.ntiles, "psi", loc.psi );
        if ( out_perm )
            *out_perm = std::move( P );
    }

    template <typename DataT, typename intT>
    void reorder_rectangular( CSR<DataT, intT>& A,
                              Params p = Params{},
                              std::vector<size_t>* out_row_perm = nullptr,
                              std::vector<size_t>* out_col_perm = nullptr,
                              Stats* st = nullptr ) {
        check_params( p );
        const size_t N = static_cast<size_t>( A.rows );
        const size_t M = static_cast<size_t>( A.cols );
        const size_t nnz = A.col_ind.size();
        LOG_INFO( "msg",
                  "HALO rectangular start",
                  "b",
                  p.b,
                  "K",
                  p.K,
                  "sketch",
                  sketch_type_name( p.sketch_type ),
                  "pack",
                  pack_mode_name( p.pack_mode ),
                  "part_mode",
                  p.partition_mode );

        const auto t_start = std::chrono::steady_clock::now();
        Stats loc;
        std::vector<size_t> rdeg, cdeg;
        detail::row_degrees( A, rdeg );
        detail::col_degrees_streaming( A, cdeg );

        double r_mn, r_sd, c_mn, c_sd;
        detail::degree_stats( rdeg, r_mn, r_sd );
        detail::degree_stats( cdeg, c_mn, c_sd );

        const size_t tau_row = detail::compute_hub_tau( rdeg, r_mn, r_sd, p.hub_frac, 64 );
        const size_t tau_col = detail::compute_hub_tau( cdeg, c_mn, c_sd, p.hub_frac, 64 );

        Bitset is_hub_row( N ), is_hub_col( M );
        const int nthreads = detail::active_threads( std::max( N, M ), nnz );
        if ( tau_row < std::numeric_limits<size_t>::max() ) {
#pragma omp parallel for schedule( static ) num_threads( nthreads )
            for ( size_t r = 0; r < N; ++r )
                if ( rdeg[r] >= tau_row )
                    is_hub_row.set_atomic( r );
        }
        if ( tau_col < std::numeric_limits<size_t>::max() ) {
#pragma omp parallel for schedule( static ) num_threads( nthreads )
            for ( size_t c = 0; c < M; ++c )
                if ( cdeg[c] >= tau_col )
                    is_hub_col.set_atomic( c );
        }

        CSR<uint8_t, size_t> AT;
        detail::build_transpose_csr( A, cdeg, AT );

        std::vector<size_t> row_perm, row_wave;
        std::vector<uint32_t> col_perm( M ), col_perm_inv( M );
        size_t best_blocks = 0;

        detail::dispatch_k_cap( p.K, [&]( auto k_cap_tag ) {
            constexpr size_t K_CAP = decltype( k_cap_tag )::value;
            const size_t K_eff = std::min<size_t>( p.K, K_CAP );

            const auto t_sk0 = std::chrono::steady_clock::now();
            std::vector<detail::BottomKSketch<K_CAP>> sk_row;
            std::vector<detail::Sketch128> sk128_row;

            if ( p.sketch_type == SketchType::BottomKFractional ||
                 p.sketch_type == SketchType::BottomKUnweighted ) {
                const bool frac = ( p.sketch_type == SketchType::BottomKFractional );
                detail::build_col_bottomk_sketches<K_CAP>(
                    A, is_hub_col, cdeg, p.seed, ( N == M ), K_eff, frac, sk_row );
            } else if ( p.sketch_type == SketchType::Sketch128Legacy ) {
                detail::build_row_sketches128(
                    A, is_hub_col, cdeg, p.seed, ( N == M ), p.K, sk128_row );
            }
            const auto t_sk1 = std::chrono::steady_clock::now();
            loc.sketch_ms = detail::elapsed_ms( t_sk0, t_sk1 );

            const auto t_w0 = std::chrono::steady_clock::now();
            if ( p.partition_mode ) {
                const size_t k_eff = effective_part_k( p );
                if ( p.multilevel_part && p.fm_passes > 0 && k_eff >= 2 ) {
                    if ( p.sketch_type == SketchType::None ) {
                        detail::ml::multilevel_partition_hypergraph_fn(
                            A,
                            AT,
                            []( uint32_t, uint32_t ) noexcept -> float { return 0.0f; },
                            false,
                            k_eff,
                            p.part_eps,
                            p.seed,
                            row_perm );
                    } else if ( p.sketch_type == SketchType::Sketch128Legacy ) {
                        detail::ml::multilevel_partition_hypergraph_fn(
                            A,
                            AT,
                            [&]( uint32_t u, uint32_t v ) noexcept -> float {
                                return static_cast<float>(
                                           detail::overlap128( sk128_row[u], sk128_row[v] ) ) *
                                       ( 1.0f / 16.0f );
                            },
                            true,
                            k_eff,
                            p.part_eps,
                            p.seed,
                            row_perm );
                    } else {
                        detail::ml::multilevel_partition_hypergraph_fn(
                            A,
                            AT,
                            [&]( uint32_t u, uint32_t v ) noexcept -> float {
                                return detail::bottomk_jaccard( sk_row[u], sk_row[v], K_eff );
                            },
                            true,
                            k_eff,
                            p.part_eps,
                            p.seed,
                            row_perm );
                    }
                } else if ( p.sketch_type == SketchType::None ) {
                    detail::dyadic_partition_order_fn(
                        A,
                        &AT,
                        rdeg,
                        is_hub_row,
                        is_hub_col,
                        []( uint32_t, uint32_t ) noexcept -> float { return 0.0f; },
                        p.part_levels,
                        p.fm_passes,
                        p.part_eps,
                        p.max_bal_penalty,
                        p.strict_nnz_balance,
                        row_perm );
                } else if ( p.sketch_type == SketchType::Sketch128Legacy ) {
                    detail::dyadic_partition_order_fn(
                        A,
                        &AT,
                        rdeg,
                        is_hub_row,
                        is_hub_col,
                        [&]( uint32_t u, uint32_t v ) noexcept -> float {
                            return static_cast<float>(
                                       detail::overlap128( sk128_row[u], sk128_row[v] ) ) *
                                   ( 1.0f / 16.0f );
                        },
                        p.part_levels,
                        p.fm_passes,
                        p.part_eps,
                        p.max_bal_penalty,
                        p.strict_nnz_balance,
                        row_perm );
                } else {
                    detail::dyadic_partition_order<K_CAP>( A,
                                                           &AT,
                                                           rdeg,
                                                           is_hub_row,
                                                           is_hub_col,
                                                           sk_row,
                                                           K_eff,
                                                           p.part_levels,
                                                           p.fm_passes,
                                                           p.part_eps,
                                                           p.max_bal_penalty,
                                                           p.strict_nnz_balance,
                                                           row_perm );
                }
            } else {
                if ( p.sketch_type == SketchType::None ) {
                    detail::la_wavefront_bipartite_fn(
                        A,
                        AT,
                        rdeg,
                        cdeg,
                        is_hub_row,
                        is_hub_col,
                        []( uint32_t, uint32_t ) noexcept -> float { return 0.0f; },
                        row_wave,
                        col_perm,
                        col_perm_inv );
                } else if ( p.sketch_type == SketchType::Sketch128Legacy ) {
                    detail::la_wavefront_bipartite_fn(
                        A,
                        AT,
                        rdeg,
                        cdeg,
                        is_hub_row,
                        is_hub_col,
                        [&]( uint32_t u, uint32_t v ) noexcept -> float {
                            return static_cast<float>(
                                       detail::overlap128( sk128_row[u], sk128_row[v] ) ) *
                                   ( 1.0f / 16.0f );
                        },
                        row_wave,
                        col_perm,
                        col_perm_inv );
                } else {
                    detail::la_wavefront_bipartite<K_CAP>( A,
                                                           AT,
                                                           rdeg,
                                                           cdeg,
                                                           is_hub_row,
                                                           is_hub_col,
                                                           sk_row,
                                                           K_eff,
                                                           row_wave,
                                                           col_perm,
                                                           col_perm_inv );
                }
            }
            const auto t_w1 = std::chrono::steady_clock::now();
            loc.wave_ms = detail::elapsed_ms( t_w0, t_w1 );
        } );

        bool have_blocks = false;
        if ( p.partition_mode ) {
            if ( N == M ) {
#pragma omp parallel for schedule( static ) num_threads( nthreads )
                for ( size_t i = 0; i < N; ++i ) {
                    col_perm[i] = static_cast<uint32_t>( row_perm[i] );
                    col_perm_inv[row_perm[i]] = static_cast<uint32_t>( i );
                }
            } else {
                detail::align_columns_to_blocks(
                    A, cdeg, row_perm, p.part_levels, col_perm, col_perm_inv );
            }
            const size_t n_parts = effective_part_k( p );
            const PackMode eff_pm = detail::effective_pack_mode( p );
            if ( p.part_leaf_pack && eff_pm != PackMode::None && p.b > 1 && N > 0 &&
                 N / std::min<size_t>( n_parts, N ) >= 2 * p.b ) {
                const unsigned log2b = log2_pow2( p.b );
                const bool frac = ( p.sketch_type != SketchType::BottomKUnweighted );
                const auto t_p0 = std::chrono::steady_clock::now();
                std::vector<size_t> row_leaf;
                detail::best_fit_bottomk_pack_partitioned( A,
                                                           is_hub_col,
                                                           col_perm_inv,
                                                           log2b,
                                                           row_perm,
                                                           n_parts,
                                                           p.b,
                                                           p.K,
                                                           p.M_open,
                                                           p.open_theta,
                                                           p.seed,
                                                           frac,
                                                           p.score_by_jaccard,
                                                           row_leaf );
                const auto t_p1 = std::chrono::steady_clock::now();
                loc.pack_ms = detail::elapsed_ms( t_p0, t_p1 );
                row_perm = std::move( row_leaf );
                if ( N == M ) {
#pragma omp parallel for schedule( static ) num_threads( nthreads )
                    for ( size_t i = 0; i < N; ++i ) {
                        col_perm[i] = static_cast<uint32_t>( row_perm[i] );
                        col_perm_inv[row_perm[i]] = static_cast<uint32_t>( i );
                    }
                }
            }
            loc.endtoend_ms = detail::elapsed_ms( t_start, std::chrono::steady_clock::now() );
        } else {
            const unsigned log2b = log2_pow2( p.b );
            const PackMode eff_pm = detail::effective_pack_mode( p );

            const auto t_p0 = std::chrono::steady_clock::now();
            std::vector<size_t> row_pack;
            detail::run_selected_packer(
                A, is_hub_col, col_perm_inv, log2b, row_wave, p, row_pack );
            const auto t_p1 = std::chrono::steady_clock::now();
            loc.pack_ms = detail::elapsed_ms( t_p0, t_p1 );

            if ( !p.precompress_tiles ) {
                row_perm = std::move( row_pack );
                loc.endtoend_ms =
                    detail::elapsed_ms( t_start, std::chrono::steady_clock::now() );
            } else {
                // Internal guard & Stage-2 decisions ARE included in endtoend_ms.
                const size_t pack_blocks =
                    detail::count_blocks_perm( A, row_pack, col_perm_inv, p.b );
                const size_t wave_blocks =
                    detail::count_blocks_perm( A, row_wave, col_perm_inv, p.b );
                best_blocks = pack_blocks;
                row_perm = std::move( row_pack );
                if ( wave_blocks < best_blocks ) {
                    best_blocks = wave_blocks;
                    row_perm = std::move( row_wave );
                }

                // Stage 2 Stripe-Coherent Column Tile Refinement (uses the same selected packer)
                if ( N > 0 && M > 0 && eff_pm != PackMode::None ) {
                    std::vector<uint32_t> col_perm2, col_perm_inv2;
                    detail::stripe_coherent_col_order(
                        A, cdeg, is_hub_col, row_perm, p.b, col_perm2, col_perm_inv2 );
                    std::vector<size_t> row_pack2;
                    const auto t_p2_0 = std::chrono::steady_clock::now();
                    detail::run_selected_packer(
                        A, is_hub_col, col_perm_inv2, log2b, row_perm, p, row_pack2 );
                    const auto t_p2_1 = std::chrono::steady_clock::now();
                    loc.pack_ms += detail::elapsed_ms( t_p2_0, t_p2_1 );

                    const size_t blocks_c2 =
                        detail::count_blocks_perm( A, row_perm, col_perm_inv2, p.b );
                    const size_t blocks_p2 =
                        detail::count_blocks_perm( A, row_pack2, col_perm_inv2, p.b );
                    const size_t best2 = std::min( blocks_c2, blocks_p2 );
                    if ( best2 < best_blocks ) {
                        best_blocks = best2;
                        col_perm = std::move( col_perm2 );
                        col_perm_inv = std::move( col_perm_inv2 );
                        if ( blocks_p2 <= blocks_c2 )
                            row_perm = std::move( row_pack2 );
                    }
                }
                have_blocks = true;
                loc.endtoend_ms =
                    detail::elapsed_ms( t_start, std::chrono::steady_clock::now() );
            }
        }

        // Purely diagnostic metrics (excluded from endtoend_ms)
        if ( !have_blocks )
            best_blocks = detail::count_blocks_perm( A, row_perm, col_perm_inv, p.b );
        const size_t nhr = is_hub_row.count();
        const size_t nhc = is_hub_col.count();
        loc.tau_row = tau_row;
        loc.tau_col = tau_col;
        loc.n_hub_rows = nhr;
        loc.n_hub_cols = nhc;
        loc.n_core_rows = N - nhr;
        loc.n_core_cols = M - nhc;
        loc.ntiles = best_blocks;
        loc.min_tile_blocks = detail::count_min_tile_blocks( A, col_perm_inv, p.b );
        loc.utopian_blocks = ( nnz + p.b * p.b - 1 ) / ( p.b * p.b );
        detail::finalize_stats_metrics( loc, nnz, p.b );

        size_t nnz_after = A.col_ind.size();
        if ( nnz_after != nnz ) {
            LOG_WARN( "msg",
                      "HALO rectangular: nnz changed during reordering!",
                      "nnz_before",
                      nnz,
                      "nnz_after",
                      nnz_after );
        }
        club::halo::apply_row_perm( A, row_perm );
        std::vector<size_t> Q( M );
#pragma omp parallel for schedule( static ) num_threads( nthreads )
        for ( size_t j = 0; j < M; ++j )
            Q[j] = col_perm[j];
        club::halo::apply_col_perm( A, Q );

        size_t nnz_after2 = A.col_ind.size();
        if ( nnz_after2 != nnz_after ) {
            LOG_WARN( "msg",
                      "HALO rectangular: nnz changed during column permutation!",
                      "nnz_before",
                      nnz_after,
                      "nnz_after",
                      nnz_after2 );
        }

        if ( st )
            *st = loc;

        LOG_INFO( "msg", "HALO rectangular done", "blocks", best_blocks, "psi", loc.psi );
        if ( out_row_perm )
            *out_row_perm = std::move( row_perm );
        if ( out_col_perm )
            *out_col_perm = std::move( Q );
    }

    template <typename DataT, typename intT>
    void reorder( CSR<DataT, intT>& A,
                  Params p = Params{},
                  std::vector<size_t>* out_row_perm = nullptr,
                  std::vector<size_t>* out_col_perm = nullptr,
                  Stats* st = nullptr ) {
        const bool use_sym =
            ( A.rows == A.cols ) &&
            ( p.symmetric || detail::is_structurally_symmetric_exact( A ) );
        if ( use_sym ) {
            std::vector<size_t> sym_perm;
            reorder_symmetric( A, p, &sym_perm, st );
            if ( out_col_perm )
                *out_col_perm = sym_perm;
            if ( out_row_perm )
                *out_row_perm = std::move( sym_perm );
        } else {
            reorder_rectangular( A, p, out_row_perm, out_col_perm, st );
        }
    }

    template <typename DataT, typename intT>
    void reorder_partition( CSR<DataT, intT>& A,
                            Params p = Params{},
                            std::vector<size_t>* out_row_perm = nullptr,
                            std::vector<size_t>* out_col_perm = nullptr,
                            Stats* st = nullptr ) {
        p.partition_mode = true;
        reorder( A, p, out_row_perm, out_col_perm, st );
    }

} // namespace club::halo
