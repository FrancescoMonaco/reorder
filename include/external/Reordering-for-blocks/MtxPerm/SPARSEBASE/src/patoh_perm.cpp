/**
 * PaToH (Hypergraph Partitioning) Permutation Generator — Direct C API
 *
 * Interface: ./patoh_perm matrix.mtx output.perm [--nparts N] [--objective OBJ]
 *                                [--preset P] [--epsilon E] [--seed S] [--weighted]
 *
 * Calls PaToH v3.2 C API directly (bypassing SparseBase's PatohPartition
 * wrapper, which had an integer `final_imbalance` bug and mismatched CSC/CSR
 * xpins dimensions on rectangular/unsymmetric matrices).
 *
 * Column-net hypergraph model (supports both square and rectangular matrices):
 *   - Cells (_c = M): rows 0..M-1 (weight 1 by default, or row degree with --weighted)
 *   - Nets  (_n): columns with >= 2 unique row pins
 *   - Objective: PATOH_CONPART (connectivity-1 / KM1, default) or PATOH_CUTPART
 *
 * Matrix Market symmetric/skew-symmetric/hermitian banners are properly
 * mirrored and deduplicated so every tool sees the exact same expanded matrix.
 *
 * Output is a 1-based permutation file (new-to-old mapping):
 *   perm[new_position] = original_row_id + 1.
 */

#include <patoh.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/resource.h>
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
    std::vector<size_t> col_ptr;
    std::vector<int> row_idx;
    std::vector<int> row_deg;
};

CSC read_mtx_to_csc( const std::string& path ) {
    FILE* fp = std::fopen( path.c_str(), "rb" );
    if ( !fp ) {
        std::cerr << "[PaToH] Error: cannot open " << path << "\n";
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
        std::cerr << "[PaToH] Error: empty file " << path << "\n";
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
        std::cerr << "[PaToH] Error: failed to read matrix dimensions from " << path << "\n";
        std::fclose( fp );
        std::exit( 1 );
    }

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

bool save_permutation( const std::string& perm_file, const std::vector<int>& perm ) {
    FILE* fp = std::fopen( perm_file.c_str(), "wb" );
    if ( !fp ) {
        std::cerr << "[PaToH] Error: could not open output file " << perm_file << "\n";
        return false;
    }
    static std::vector<char> out_buf( 1 << 20 );
    std::setvbuf( fp, out_buf.data(), _IOFBF, out_buf.size() );
    for ( size_t i = 0; i < perm.size(); ++i ) {
        if ( i > 0 )
            std::fputc( ' ', fp );
        std::fprintf( fp, "%d", perm[i] + 1 );
    }
    std::fputc( '\n', fp );
    std::fclose( fp );
    return true;
}

} // namespace


int main( int argc, char* argv[] ) {
    if ( argc < 3 ) {
        std::cerr << "Usage: " << argv[0]
                  << " <matrix.mtx> <output.perm> [--nparts N] [--objective OBJ]\n"
                  << "       [--preset speed|default|quality] [--epsilon E] [--seed S] [--weighted]\n"
                  << "Generates a PaToH column-net hypergraph partitioning permutation.\n"
                  << "Optional flags:\n"
                  << "  --nparts N       number of partitions (default: 128)\n"
                  << "  --objective OBJ  connectivity or cut (default: connectivity)\n"
                  << "  --preset P       speed, default, or quality (default: quality)\n"
                  << "  --epsilon E      final imbalance ratio, e.g. 0.03 (default: PaToH preset)\n"
                  << "  --seed S         random seed (default: 42)\n"
                  << "  --weighted       weight cells by row degree (default: unit weights)\n";
        return 1;
    }

    const std::string mtx_file = argv[1];
    const std::string perm_file = argv[2];

    int num_parts = 128;
    if ( const std::string s = get_flag_value( argc, argv, "--nparts" ); !s.empty() )
        num_parts = std::stoi( s );

    const std::string obj_str = to_lower( get_flag_value( argc, argv, "--objective" ) );
    int cuttype = PATOH_CONPART;
    if ( obj_str == "cut" )
        cuttype = PATOH_CUTPART;
    else if ( !obj_str.empty() && obj_str != "connectivity" && obj_str != "con" && obj_str != "km1" )
        std::cerr << "[PaToH] Warning: unknown objective '" << obj_str << "', using 'connectivity'\n";

    const std::string preset_str = to_lower( get_flag_value( argc, argv, "--preset" ) );
    int sugparam = PATOH_SUGPARAM_QUALITY;
    if ( preset_str == "speed" )
        sugparam = PATOH_SUGPARAM_SPEED;
    else if ( preset_str == "default" )
        sugparam = PATOH_SUGPARAM_DEFAULT;
    else if ( !preset_str.empty() && preset_str != "quality" )
        std::cerr << "[PaToH] Warning: unknown preset '" << preset_str << "', using 'quality'\n";

    double epsilon = -1.0;
    if ( const std::string s = get_flag_value( argc, argv, "--epsilon" ); !s.empty() )
        epsilon = std::stod( s );

    int seed = 42;
    if ( const std::string s = get_flag_value( argc, argv, "--seed" ); !s.empty() )
        seed = std::stoi( s );

    const bool weighted = has_flag( argc, argv, "--weighted" );

    // ---- Load matrix ----
    double t0 = now_sec();
    CSC csc = read_mtx_to_csc( mtx_file );
    double load_ms = ( now_sec() - t0 ) * 1000.0;

    if ( csc.rows > INT_MAX || csc.cols > INT_MAX || csc.nnz > INT_MAX ) {
        std::cerr << "[PaToH] Error: matrix exceeds 32-bit int limits of PaToH ("
                  << csc.rows << " x " << csc.cols << ", nnz=" << csc.nnz << ")\n";
        return 1;
    }

    const int m = static_cast<int>( csc.rows );
    const int n = static_cast<int>( csc.cols );

    if ( num_parts < 1 )
        num_parts = 1;
    if ( num_parts > m ) {
        std::cerr << "[PaToH] Warning: nparts (" << num_parts << ") > #rows (" << m
                  << "); clamping to " << m << "\n";
        num_parts = m;
    }

    std::cerr << "[PaToH] Matrix: " << m << " x " << n << ", nnz=" << csc.nnz
              << ", nparts=" << num_parts
              << ", objective=" << ( cuttype == PATOH_CONPART ? "connectivity" : "cut" )
              << ", preset=" << ( sugparam == PATOH_SUGPARAM_SPEED ? "speed"
                                  : ( sugparam == PATOH_SUGPARAM_DEFAULT ? "default" : "quality" ) )
              << "\n";

    if ( num_parts <= 1 || m <= 1 ) {
        std::vector<int> perm( m );
        std::iota( perm.begin(), perm.end(), 0 );
        bool ok = save_permutation( perm_file, perm );
        std::printf( "<Timer>[loading] %.6f ms\n", load_ms );
        std::printf( "<Timer>[hg_build] 0.000000 ms\n" );
        std::printf( "<Timer>[reordering] 0.000000 ms\n" );
        std::printf( "<Timer>[total_inmem] 0.000000 ms\n" );
        std::printf( "<Metric>[rows] %d\n", m );
        std::printf( "<Metric>[cols] %d\n", n );
        std::printf( "<Metric>[nnz] %ld\n", csc.nnz );
        std::printf( "<Metric>[nets] 0\n" );
        std::printf( "<Metric>[pins] 0\n" );
        std::printf( "<Metric>[peak_rss_mb] %.3f\n", peak_rss_mb() );
        return ok ? 0 : 1;
    }

    // ---- Build exact CSC column-net hypergraph ----
    double tb0 = now_sec();
    std::vector<int> xpins;
    std::vector<int> pins;
    xpins.reserve( static_cast<size_t>( n ) + 1 );
    pins.reserve( static_cast<size_t>( csc.nnz ) );
    xpins.push_back( 0 );

    for ( int c = 0; c < n; ++c ) {
        const size_t start = csc.col_ptr[c];
        const size_t end = csc.col_ptr[c + 1];
        if ( end - start < 2 )
            continue;
        for ( size_t p = start; p < end; ++p )
            pins.push_back( csc.row_idx[p] );
        xpins.push_back( static_cast<int>( pins.size() ) );
    }
    const int num_nets = static_cast<int>( xpins.size() ) - 1;
    const int num_pins = static_cast<int>( pins.size() );

    std::vector<int> cwghts( m, 1 );
    if ( weighted ) {
        for ( int r = 0; r < m; ++r )
            cwghts[r] = std::max( 1, csc.row_deg[r] );
    }
    std::vector<int> nwghts( std::max( 1, num_nets ), 1 );

    // Release CSC arrays before PaToH_Alloc
    {
        std::vector<size_t>().swap( csc.col_ptr );
        std::vector<int>().swap( csc.row_idx );
        std::vector<int>().swap( csc.row_deg );
    }
    double hg_build_ms = ( now_sec() - tb0 ) * 1000.0;

    if ( num_nets == 0 ) {
        std::vector<int> perm( m );
        std::iota( perm.begin(), perm.end(), 0 );
        bool ok = save_permutation( perm_file, perm );
        std::printf( "<Timer>[loading] %.6f ms\n", load_ms );
        std::printf( "<Timer>[hg_build] %.6f ms\n", hg_build_ms );
        std::printf( "<Timer>[reordering] 0.000000 ms\n" );
        std::printf( "<Timer>[total_inmem] %.6f ms\n", hg_build_ms );
        std::printf( "<Metric>[rows] %d\n", m );
        std::printf( "<Metric>[cols] %d\n", n );
        std::printf( "<Metric>[nnz] %ld\n", csc.nnz );
        std::printf( "<Metric>[nets] 0\n" );
        std::printf( "<Metric>[pins] 0\n" );
        std::printf( "<Metric>[peak_rss_mb] %.3f\n", peak_rss_mb() );
        return ok ? 0 : 1;
    }

    std::cerr << "[PaToH] Hypergraph: _c=" << m << " cells, _n=" << num_nets
              << " nets, pins=" << num_pins << "\n";

    // ---- Configure and run PaToH ----
    PaToH_Parameters args;
    PaToH_Initialize_Parameters( &args, cuttype, sugparam );
    args._k = num_parts;
    args.seed = seed;
    args.outputdetail = PATOH_OD_NONE;
    if ( epsilon >= 0.0 ) {
        args.final_imbal = epsilon;
        if ( args.init_imbal < epsilon )
            args.init_imbal = std::max( epsilon, std::min( 0.5, epsilon * 2.0 ) );
    }

    std::vector<int> partvec( m, 0 );
    std::vector<int> partweights( num_parts, 0 );
    int cut = 0;

    double r0 = now_sec();
    if ( PaToH_Alloc( &args, m, num_nets, 1, cwghts.data(), nwghts.data(),
                      xpins.data(), pins.data() ) != 0 ) {
        std::cerr << "[PaToH] Error: PaToH_Alloc failed\n";
        return 1;
    }

    PaToH_Part( &args, m, num_nets, 1, 0, cwghts.data(), nwghts.data(),
                xpins.data(), pins.data(), nullptr,
                partvec.data(), partweights.data(), &cut );

    // Counting/bucket sort by partition ID (O(m + k), stable within partition)
    std::vector<size_t> counts( static_cast<size_t>( num_parts ) + 1, 0 );
    for ( int i = 0; i < m; ++i ) {
        int p = partvec[i];
        if ( p < 0 || p >= num_parts )
            p = 0;
        counts[static_cast<size_t>( p ) + 1]++;
    }
    for ( int p = 0; p < num_parts; ++p )
        counts[static_cast<size_t>( p ) + 1] += counts[static_cast<size_t>( p )];

    std::vector<int> perm( m );
    std::vector<size_t> cursor = counts;
    for ( int i = 0; i < m; ++i ) {
        int p = partvec[i];
        if ( p < 0 || p >= num_parts )
            p = 0;
        perm[cursor[static_cast<size_t>( p )]++] = i;
    }
    double reorder_ms = ( now_sec() - r0 ) * 1000.0;
    const double rss_mb = peak_rss_mb();

    PaToH_Free();

    std::cerr << "[PaToH] Cut=" << cut << ", saving permutation to: " << perm_file << "\n";
    const bool ok = save_permutation( perm_file, perm );
    std::cerr << "[PaToH] " << ( ok ? "Success" : "Failed" ) << "\n";

    std::printf( "<Timer>[loading] %.6f ms\n", load_ms );
    std::printf( "<Timer>[hg_build] %.6f ms\n", hg_build_ms );
    std::printf( "<Timer>[reordering] %.6f ms\n", reorder_ms );
    std::printf( "<Timer>[total_inmem] %.6f ms\n", hg_build_ms + reorder_ms );
    std::printf( "<Metric>[rows] %d\n", m );
    std::printf( "<Metric>[cols] %d\n", n );
    std::printf( "<Metric>[nnz] %ld\n", csc.nnz );
    std::printf( "<Metric>[nets] %d\n", num_nets );
    std::printf( "<Metric>[pins] %d\n", num_pins );
    std::printf( "<Metric>[patoh_cut] %d\n", cut );
    std::printf( "<Metric>[peak_rss_mb] %.3f\n", rss_mb );

    return ok ? 0 : 1;
}
