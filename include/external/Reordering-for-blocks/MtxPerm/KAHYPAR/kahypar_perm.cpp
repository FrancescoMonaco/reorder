/**
 * mt-kahypar Partitioning-based Permutation Generator
 *
 * Interface: ./kahypar_perm matrix.mtx output.perm [--nparts N] [--epsilon E]
 *                                [--preset P] [--objective O] [--model M]
 *                                [--threads T] [--seed S] [--weighted]
 *
 * Generates a reordering based on mt-kahypar (Mt-KaHyPar) hypergraph or graph
 * partitioning. Vertices (rows) sharing a partition are placed contiguously
 * (stable-sorted by partition ID), producing a block-structured ordering.
 *
 * Modeling modes (--model):
 *   hypergraph : Exact column-net hypergraph (supports square & rectangular
 *                matrices). Each row is a hypernode (0..M-1) and each column
 *                with >= 2 unique pins is a hyperedge connecting the rows that
 *                share a nonzero in that column. Minimizing KM1 connectivity
 *                directly minimizes the number of row-partitions touched by
 *                each column (x-vector / column-tile reuse).
 *   graph      : Undirected 2-pin graph on a square matrix (legacy default for
 *                backward compatibility with existing pipelines). Each stored
 *                nonzero A[i][j] (i != j) becomes an undirected edge {i, j}.
 *
 * Matrix Market symmetric/skew-symmetric/hermitian banners are properly
 * mirrored and deduplicated so every tool sees the exact same expanded CSR/CSC.
 *
 * Output is a 1-based permutation file (new-to-old mapping):
 *   perm[new_position] = original_row_id + 1.
 *
 * Reference:
 *   Gottesbueren et al., "Scalable High-Quality Hypergraph Partitioning",
 *   ACM Trans. Algorithms 20(1), 2024.  https://github.com/kahypar/mt-kahypar
 */

#include <mtkahypar.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <utility>
#include <vector>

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

std::string get_flag_value( int argc, char* argv[], const std::string& flag ) {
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

struct CSC {
    long rows = 0;
    long cols = 0;
    long nnz = 0;
    std::vector<size_t> col_ptr;   // length cols + 1
    std::vector<int> row_idx;      // sorted unique row indices per column
    std::vector<int> row_deg;      // row degree (number of unique nonzeros)
};

// Fast Matrix Market coordinate reader that mirrors symmetric/skew-symmetric/
// hermitian entries and deduplicates (row, col) pairs identically to
// club::CSR::read_from_mtx and scipy.io.mmread.
CSC read_mtx_to_csc( const std::string& path ) {
    FILE* fp = std::fopen( path.c_str(), "rb" );
    if ( !fp ) {
        std::cerr << "[KaHyPar-Part] Error: cannot open " << path << "\n";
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
            // No banner; rewind to parse dims
            std::rewind( fp );
        }
    } else {
        std::cerr << "[KaHyPar-Part] Error: empty file " << path << "\n";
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
        std::cerr << "[KaHyPar-Part] Error: failed to read matrix dimensions from " << path << "\n";
        std::fclose( fp );
        std::exit( 1 );
    }

    // First pass into flat (col, row) pair array (packed into uint64_t for fast sort+dedup)
    const size_t est = is_symmetric ? static_cast<size_t>( nnz_file ) * 2
                                    : static_cast<size_t>( nnz_file );
    std::vector<uint64_t> col_row_keys;
    col_row_keys.reserve( est );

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

        col_row_keys.push_back( ( static_cast<uint64_t>( c ) << 32 ) | static_cast<uint32_t>( r ) );
        if ( is_symmetric && r != c && c < m && r < n ) {
            col_row_keys.push_back(
                ( static_cast<uint64_t>( r ) << 32 ) | static_cast<uint32_t>( c ) );
        }
    }
    std::fclose( fp );

    std::sort( col_row_keys.begin(), col_row_keys.end() );
    col_row_keys.erase( std::unique( col_row_keys.begin(), col_row_keys.end() ),
                        col_row_keys.end() );

    CSC csc;
    csc.rows = m;
    csc.cols = n;
    csc.nnz = static_cast<long>( col_row_keys.size() );
    csc.col_ptr.assign( static_cast<size_t>( n ) + 1, 0 );
    csc.row_idx.resize( col_row_keys.size() );
    csc.row_deg.assign( static_cast<size_t>( m ), 0 );

    for ( size_t idx = 0; idx < col_row_keys.size(); ++idx ) {
        uint32_t c = static_cast<uint32_t>( col_row_keys[idx] >> 32 );
        uint32_t r = static_cast<uint32_t>( col_row_keys[idx] & 0xffffffffULL );
        csc.col_ptr[c + 1]++;
        csc.row_idx[idx] = static_cast<int>( r );
        csc.row_deg[r]++;
    }
    for ( long c = 0; c < n; ++c )
        csc.col_ptr[c + 1] += csc.col_ptr[c];

    return csc;
}

bool save_permutation( const std::string& perm_file, const std::vector<long>& perm ) {
    FILE* fp = std::fopen( perm_file.c_str(), "wb" );
    if ( !fp ) {
        std::cerr << "[KaHyPar-Part] Error: could not open output file " << perm_file << "\n";
        return false;
    }
    static std::vector<char> out_buf( 1 << 20 );
    std::setvbuf( fp, out_buf.data(), _IOFBF, out_buf.size() );
    for ( size_t i = 0; i < perm.size(); ++i ) {
        if ( i > 0 )
            std::fputc( ' ', fp );
        std::fprintf( fp, "%ld", perm[i] + 1 );
    }
    std::fputc( '\n', fp );
    std::fclose( fp );
    return true;
}

} // namespace


int main( int argc, char* argv[] ) {
    if ( argc < 3 ) {
        std::cerr << "Usage: " << argv[0]
                  << " <matrix.mtx> <output.perm> [--nparts N] [--epsilon E]\n"
                  << "       [--preset default|quality|deterministic|large_k]\n"
                  << "       [--objective cut|km1|soed] [--model graph|hypergraph]\n"
                  << "       [--threads T] [--seed S] [--weighted]\n"
                  << "Generates an mt-kahypar partitioning-based permutation.\n"
                  << "Optional flags:\n"
                  << "  --nparts N      number of blocks/partitions (default: 128)\n"
                  << "  --epsilon E     allowed imbalance, e.g. 0.03 (default: 0.03)\n"
                  << "  --preset P      default, quality, deterministic, or large_k (default: default)\n"
                  << "  --objective O   cut, km1 or soed (default: cut for graph, km1 for hypergraph)\n"
                  << "  --model M       graph or hypergraph (default: graph)\n"
                  << "  --threads T     number of threads (default: all cores)\n"
                  << "  --seed S        random seed (default: 42)\n"
                  << "  --weighted      weight hypernodes by row degree (default: unit weights)\n";
        return 1;
    }

    const std::string mtx_file = argv[1];
    const std::string perm_file = argv[2];

    long nparts = 128;
    if ( const std::string s = get_flag_value( argc, argv, "--nparts" ); !s.empty() )
        nparts = std::stol( s );
    double epsilon = 0.03;
    if ( const std::string s = get_flag_value( argc, argv, "--epsilon" ); !s.empty() )
        epsilon = std::stod( s );
    long seed = 42;
    if ( const std::string s = get_flag_value( argc, argv, "--seed" ); !s.empty() )
        seed = std::stol( s );
    const bool weighted = has_flag( argc, argv, "--weighted" );

    const std::string model_str = to_lower( get_flag_value( argc, argv, "--model" ) );
    const bool use_hypergraph = ( model_str == "hypergraph" || model_str == "hg" || model_str == "colnet" );
    if ( !model_str.empty() && !use_hypergraph && model_str != "graph" ) {
        std::cerr << "[KaHyPar-Part] Warning: unknown model '" << model_str << "', using 'graph'\n";
    }

    const std::string preset_str = to_lower( get_flag_value( argc, argv, "--preset" ) );
    mt_kahypar_preset_type_t preset = DEFAULT;
    if ( preset_str == "quality" )
        preset = QUALITY;
    else if ( preset_str == "deterministic" )
        preset = DETERMINISTIC;
    else if ( preset_str == "large_k" || preset_str == "largek" )
        preset = LARGE_K;
    else if ( !preset_str.empty() && preset_str != "default" )
        std::cerr << "[KaHyPar-Part] Warning: unknown preset '" << preset_str << "', using 'default'\n";

    const std::string obj_str = to_lower( get_flag_value( argc, argv, "--objective" ) );
    mt_kahypar_objective_t objective = use_hypergraph ? KM1 : CUT;
    if ( obj_str == "km1" )
        objective = KM1;
    else if ( obj_str == "soed" )
        objective = SOED;
    else if ( obj_str == "cut" )
        objective = CUT;
    else if ( !obj_str.empty() )
        std::cerr << "[KaHyPar-Part] Warning: unknown objective '" << obj_str << "', using default\n";

    size_t threads = std::thread::hardware_concurrency();
    if ( threads == 0 )
        threads = 1;
    if ( const std::string s = get_flag_value( argc, argv, "--threads" ); !s.empty() )
        threads = static_cast<size_t>( std::max( 1L, std::stol( s ) ) );

    // ---- Load matrix ----
    double t0 = now_sec();
    CSC csc = read_mtx_to_csc( mtx_file );
    double load_ms = ( now_sec() - t0 ) * 1000.0;

    const long m = csc.rows;
    const long n = csc.cols;
    if ( !use_hypergraph && m != n ) {
        std::cerr << "[KaHyPar-Part] Error: --model graph requires a square matrix. Got "
                  << m << " x " << n << " (use --model hypergraph for rectangular matrices)\n";
        return 1;
    }

    if ( nparts < 1 )
        nparts = 1;
    if ( nparts > m ) {
        std::cerr << "[KaHyPar-Part] Warning: nparts (" << nparts
                  << ") > #rows (" << m << "); clamping to " << m << "\n";
        nparts = m;
    }

    std::cerr << "[KaHyPar-Part] Matrix: " << m << " x " << n
              << ", nnz=" << csc.nnz
              << ", model=" << ( use_hypergraph ? "hypergraph" : "graph" )
              << ", nparts=" << nparts
              << ", eps=" << epsilon
              << ", threads=" << threads << "\n";

    // Trivial case: k == 1 or m <= 1
    if ( nparts <= 1 || m <= 1 ) {
        std::vector<long> order( m );
        std::iota( order.begin(), order.end(), 0 );
        bool ok = save_permutation( perm_file, order );
        std::printf( "<Timer>[loading] %.6f ms\n", load_ms );
        std::printf( "<Timer>[hg_build] 0.000000 ms\n" );
        std::printf( "<Timer>[reordering] 0.000000 ms\n" );
        std::printf( "<Timer>[total_inmem] 0.000000 ms\n" );
        std::printf( "<Metric>[rows] %ld\n", m );
        std::printf( "<Metric>[cols] %ld\n", n );
        std::printf( "<Metric>[nnz] %ld\n", csc.nnz );
        std::printf( "<Metric>[nets] 0\n" );
        std::printf( "<Metric>[pins] 0\n" );
        std::printf( "<Metric>[peak_rss_mb] %.3f\n", peak_rss_mb() );
        return ok ? 0 : 1;
    }

    // ---- Build hypergraph / graph structure ----
    double tb0 = now_sec();
    std::vector<size_t> hyperedge_indices;
    std::vector<mt_kahypar_hypernode_id_t> hyperedges;
    std::vector<mt_kahypar_hypernode_weight_t> node_weights( m, 1 );
    if ( weighted ) {
        for ( long r = 0; r < m; ++r )
            node_weights[r] = std::max( 1, csc.row_deg[r] );
    }

    size_t num_nets = 0;
    size_t num_pins = 0;

    if ( use_hypergraph ) {
        // Exact column-net hypergraph: each column with >= 2 unique pins is a net
        hyperedge_indices.reserve( static_cast<size_t>( n ) + 1 );
        hyperedges.reserve( static_cast<size_t>( csc.nnz ) );
        hyperedge_indices.push_back( 0 );
        for ( long c = 0; c < n; ++c ) {
            const size_t start = csc.col_ptr[c];
            const size_t end = csc.col_ptr[c + 1];
            const size_t sz = end - start;
            if ( sz < 2 )
                continue;  // 0-pin and 1-pin nets can never be cut
            for ( size_t p = start; p < end; ++p )
                hyperedges.push_back( static_cast<mt_kahypar_hypernode_id_t>( csc.row_idx[p] ) );
            hyperedge_indices.push_back( hyperedges.size() );
        }
        num_nets = hyperedge_indices.size() - 1;
        num_pins = hyperedges.size();
    } else {
        // Undirected 2-pin graph: deduplicated {min(r,c), max(r,c)} for r != c
        std::vector<uint64_t> edge_keys;
        edge_keys.reserve( static_cast<size_t>( csc.nnz ) );
        for ( long c = 0; c < n; ++c ) {
            for ( size_t p = csc.col_ptr[c]; p < csc.col_ptr[c + 1]; ++p ) {
                long r = csc.row_idx[p];
                if ( r == c )
                    continue;
                long u = std::min( r, c );
                long v = std::max( r, c );
                edge_keys.push_back(
                    ( static_cast<uint64_t>( u ) << 32 ) | static_cast<uint32_t>( v ) );
            }
        }
        std::sort( edge_keys.begin(), edge_keys.end() );
        edge_keys.erase( std::unique( edge_keys.begin(), edge_keys.end() ), edge_keys.end() );

        num_nets = edge_keys.size();
        num_pins = num_nets * 2;
        hyperedge_indices.resize( num_nets + 1 );
        hyperedges.resize( num_pins );
        for ( size_t e = 0; e < num_nets; ++e ) {
            hyperedge_indices[e] = e * 2;
            hyperedges[e * 2 + 0] =
                static_cast<mt_kahypar_hypernode_id_t>( edge_keys[e] >> 32 );
            hyperedges[e * 2 + 1] =
                static_cast<mt_kahypar_hypernode_id_t>( edge_keys[e] & 0xffffffffULL );
        }
        hyperedge_indices[num_nets] = num_pins;
    }

    // Free CSC arrays before Mt-KaHyPar allocates its internal hypergraph (fair Peak RSS)
    {
        std::vector<size_t>().swap( csc.col_ptr );
        std::vector<int>().swap( csc.row_idx );
        std::vector<int>().swap( csc.row_deg );
    }

    if ( num_nets == 0 ) {
        std::vector<long> order( m );
        std::iota( order.begin(), order.end(), 0 );
        bool ok = save_permutation( perm_file, order );
        std::printf( "<Timer>[loading] %.6f ms\n", load_ms );
        std::printf( "<Timer>[hg_build] %.6f ms\n", ( now_sec() - tb0 ) * 1000.0 );
        std::printf( "<Timer>[reordering] 0.000000 ms\n" );
        std::printf( "<Timer>[total_inmem] %.6f ms\n", ( now_sec() - tb0 ) * 1000.0 );
        std::printf( "<Metric>[rows] %ld\n", m );
        std::printf( "<Metric>[cols] %ld\n", n );
        std::printf( "<Metric>[nnz] %ld\n", csc.nnz );
        std::printf( "<Metric>[nets] 0\n" );
        std::printf( "<Metric>[pins] 0\n" );
        std::printf( "<Metric>[peak_rss_mb] %.3f\n", peak_rss_mb() );
        return ok ? 0 : 1;
    }

    std::cerr << "[KaHyPar-Part] Built " << ( use_hypergraph ? "hypergraph" : "graph" )
              << ": " << m << " nodes, " << num_nets << " nets, " << num_pins << " pins\n";

    // ---- Set up mt-kahypar ----
    mt_kahypar_initialize( threads, /* interleaved NUMA = */ true );
    mt_kahypar_set_seed( seed );

    mt_kahypar_error_t error{};
    mt_kahypar_context_t* context = mt_kahypar_context_from_preset( preset );
    if ( context == nullptr ) {
        std::cerr << "[KaHyPar-Part] Error: failed to create context\n";
        return 1;
    }
    mt_kahypar_set_partitioning_parameters(
        context, static_cast<mt_kahypar_partition_id_t>( nparts ), epsilon, objective );

    std::vector<mt_kahypar_hyperedge_weight_t> edge_weights( num_nets, 1 );
    mt_kahypar_hypergraph_t hg = mt_kahypar_create_hypergraph(
        context,
        static_cast<mt_kahypar_hypernode_id_t>( m ),
        static_cast<mt_kahypar_hyperedge_id_t>( num_nets ),
        hyperedge_indices.data(),
        hyperedges.data(),
        edge_weights.data(),
        node_weights.data(),
        &error );
    if ( hg.hypergraph == nullptr ) {
        std::cerr << "[KaHyPar-Part] Error: create_hypergraph failed: "
                  << ( error.msg ? error.msg : "(unknown)" ) << "\n";
        mt_kahypar_free_context( context );
        return 1;
    }
    double hg_build_ms = ( now_sec() - tb0 ) * 1000.0;

    // Release temporary flat arrays before partitioning
    {
        std::vector<size_t>().swap( hyperedge_indices );
        std::vector<mt_kahypar_hypernode_id_t>().swap( hyperedges );
        std::vector<mt_kahypar_hyperedge_weight_t>().swap( edge_weights );
        std::vector<mt_kahypar_hypernode_weight_t>().swap( node_weights );
    }

    // ---- Partition + build permutation ----
    double r0 = now_sec();
    mt_kahypar_partitioned_hypergraph_t phg = mt_kahypar_partition( hg, context, &error );
    if ( phg.partitioned_hg == nullptr ) {
        std::cerr << "[KaHyPar-Part] Error: partition failed: "
                  << ( error.msg ? error.msg : "(unknown)" ) << "\n";
        mt_kahypar_free_hypergraph( hg );
        mt_kahypar_free_context( context );
        return 1;
    }

    std::vector<mt_kahypar_partition_id_t> block( m );
    mt_kahypar_get_partition( phg, block.data() );

    // Counting/bucket sort by partition ID (O(m + k), stable within each partition)
    std::vector<size_t> counts( static_cast<size_t>( nparts ) + 1, 0 );
    for ( long i = 0; i < m; ++i ) {
        mt_kahypar_partition_id_t p = block[i];
        if ( p < 0 || p >= nparts )
            p = 0;
        counts[static_cast<size_t>( p ) + 1]++;
    }
    for ( long p = 0; p < nparts; ++p )
        counts[static_cast<size_t>( p ) + 1] += counts[static_cast<size_t>( p )];

    std::vector<long> order( m );
    std::vector<size_t> cursor = counts;
    for ( long i = 0; i < m; ++i ) {
        mt_kahypar_partition_id_t p = block[i];
        if ( p < 0 || p >= nparts )
            p = 0;
        order[cursor[static_cast<size_t>( p )]++] = i;
    }
    double reorder_ms = ( now_sec() - r0 ) * 1000.0;

    const double rss_mb = peak_rss_mb();
    const bool ok = save_permutation( perm_file, order );

    std::cerr << "[KaHyPar-Part] Saving permutation to: " << perm_file << "\n";
    std::cerr << "[KaHyPar-Part] " << ( ok ? "Success" : "Failed" ) << "\n";
    std::printf( "<Timer>[loading] %.6f ms\n", load_ms );
    std::printf( "<Timer>[hg_build] %.6f ms\n", hg_build_ms );
    std::printf( "<Timer>[reordering] %.6f ms\n", reorder_ms );
    std::printf( "<Timer>[total_inmem] %.6f ms\n", hg_build_ms + reorder_ms );
    std::printf( "<Metric>[rows] %ld\n", m );
    std::printf( "<Metric>[cols] %ld\n", n );
    std::printf( "<Metric>[nnz] %ld\n", csc.nnz );
    std::printf( "<Metric>[nets] %zu\n", num_nets );
    std::printf( "<Metric>[pins] %zu\n", num_pins );
    std::printf( "<Metric>[peak_rss_mb] %.3f\n", rss_mb );

    mt_kahypar_free_partitioned_hypergraph( phg );
    mt_kahypar_free_hypergraph( hg );
    mt_kahypar_free_context( context );

    return ok ? 0 : 1;
}
