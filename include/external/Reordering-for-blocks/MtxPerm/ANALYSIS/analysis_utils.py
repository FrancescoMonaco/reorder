#!/usr/bin/env python3
"""
Utility functions for matrix analysis.

Hot loops are JIT-compiled with Numba (cache=True), operating directly on
CSR/CSC index arrays. This avoids COO materialization, lexsort-based
reordering, Python dict counting, and repeated np.unique passes.
All outputs match the previous NumPy implementation exactly.
"""

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

try:
    from numba import njit, prange
    _NUMBA = True
except ImportError:  # pragma: no cover - graceful fallback without numba
    _NUMBA = False

    def njit(*dargs, **dkwargs):
        def wrap(f):
            return f
        if dargs and callable(dargs[0]):
            return dargs[0]
        return wrap

    def prange(*args):
        return range(*args)


@njit(cache=True)
def _remap_coo_inplace(rows, cols, row_inv, col_inv_or_none, use_col):
    """Apply inverse permutations to COO row/col arrays in place.

    ``row_inv[new] = old`` mapping, i.e. ``rows[i] = row_inv[rows[i]]``.
    """
    n = rows.shape[0]
    if use_col:
        for i in range(n):
            rows[i] = row_inv[rows[i]]
            cols[i] = col_inv_or_none[cols[i]]
    else:
        for i in range(n):
            rows[i] = row_inv[rows[i]]


def apply_permutation_coo(rows, cols, row_perm, col_perm, m, n, perm_type):
    """Remap COO coordinates via inverse permutations (O(nnz), one pass).

    Returns ``(new_rows, new_cols)`` as new int64 arrays with identical
    semantics to ``utils.apply_permutation`` (CSR fancy-index path),
    including validation of sizes and the SYMMETRIC square requirement.
    """
    pt = perm_type.upper() if isinstance(perm_type, str) else perm_type
    rp = np.asarray(row_perm, dtype=np.int64) if row_perm is not None else None
    cp = np.asarray(col_perm, dtype=np.int64) if col_perm is not None else None
    if rp is not None and len(rp) != m:
        raise ValueError(
            f"Row permutation size ({len(rp)}) doesn't match matrix rows ({m})")
    if cp is not None and len(cp) != n:
        raise ValueError(
            f"Column permutation size ({len(cp)}) doesn't match matrix columns ({n})")
    if pt == 'SYMMETRIC' and m != n:
        raise ValueError(f"SYMMETRIC permutation requires square matrix, got {m}x{n}")
    new_rows = np.asarray(rows, dtype=np.int64).copy()
    new_cols = np.asarray(cols, dtype=np.int64).copy()
    if rp is None and cp is None:
        return new_rows, new_cols
    row_inv = np.empty(m, dtype=np.int64)
    if rp is not None:
        row_inv[rp] = np.arange(m, dtype=np.int64)
    else:
        row_inv = np.arange(m, dtype=np.int64)
    if cp is not None:
        col_inv = np.empty(n, dtype=np.int64)
        col_inv[cp] = np.arange(n, dtype=np.int64)
        _remap_coo_inplace(new_rows, new_cols, row_inv, col_inv, True)
    else:
        _remap_coo_inplace(new_rows, new_cols, row_inv,
                           np.empty(0, dtype=np.int64), False)
    return new_rows, new_cols


def load_base_coo(matrix_path, dtype=np.float32):
    """Load a MatrixMarket file once as COO row/col + shape.

    Returns ``(rows, cols, m, n, nnz)`` with int64 COO coordinates. This is
    the shared base for the L1 batch path: every permutation remaps these
    same arrays instead of re-reading the ``.mtx`` file.
    """
    from scipy.io import mmread
    A_coo = mmread(matrix_path).tocoo()
    rows = np.asarray(A_coo.row, dtype=np.int64)
    cols = np.asarray(A_coo.col, dtype=np.int64)
    m, n = A_coo.shape
    return rows, cols, int(m), int(n), int(A_coo.nnz)


def build_csr_from_coo(rows, cols, m, n, dtype=np.float32):
    """Build a sorted CSR matrix from COO coordinates (all ones data)."""
    from scipy.sparse import coo_matrix
    data = np.ones(len(rows), dtype=dtype)
    A_csr = coo_matrix((data, (rows, cols)), shape=(m, n)).tocsr()
    A_csr.sort_indices()
    A_csr.sum_duplicates()
    return A_csr


def load_and_permute_matrix_fast(matrix_path, perm_path=None, perm_type='ROW',
                                 dtype=np.float32, base_rows=None, base_cols=None,
                                 base_shape=None, _perm_cache=None):
    """Fast equivalent of ``utils.load_and_permute_matrix`` reusing base COO.

    ``base_rows/base_cols/base_shape`` come from :func:`load_base_coo` so the
    ``.mtx`` file is read only once per batch. Permutation files are cached
    in ``_perm_cache`` (dict path -> (row_perm, col_perm)).
    """
    from utils import load_permutation_file
    if base_rows is None or base_cols is None or base_shape is None:
        base_rows, base_cols, bm, bn, _bnnz = load_base_coo(matrix_path, dtype)
        base_shape = (bm, bn)
    m, n = base_shape
    if perm_path:
        if _perm_cache is not None and perm_path in _perm_cache:
            row_perm, col_perm = _perm_cache[perm_path]
        else:
            row_perm, col_perm = load_permutation_file(perm_path, perm_type)
            if _perm_cache is not None:
                _perm_cache[perm_path] = (row_perm, col_perm)
        new_rows, new_cols = apply_permutation_coo(
            base_rows, base_cols, row_perm, col_perm, m, n, perm_type)
    else:
        new_rows = np.asarray(base_rows, dtype=np.int64)
        new_cols = np.asarray(base_cols, dtype=np.int64)
    return build_csr_from_coo(new_rows, new_cols, m, n, dtype)


def analyze_all_fast(A_csr_sorted, rows, cols, block_sizes, n_cols_for_reuse=None):
    """Run all four analyses on a sorted CSR matrix with shared structures.

    Returns ``(block, bandwidth, locality, access, csc)`` where ``csc`` is the
    (cached) CSC conversion reused across batch iterations by the caller.
    Timings are measured by the caller.
    """
    block = analyze_block_structure(A_csr_sorted, block_sizes,
                                    _rows=rows, _cols=cols)
    bandwidth = analyze_bandwidth(A_csr_sorted, _rows=rows, _cols=cols)
    A_csc = A_csr_sorted.tocsc()
    if not A_csc.has_sorted_indices:
        A_csc.sort_indices()
    locality = analyze_locality(A_csr_sorted, _csr=A_csr_sorted, _csc=A_csc)
    access = analyze_access_distances(A_csr_sorted, _csr=A_csr_sorted)
    return block, bandwidth, locality, access, A_csc
    """Run all four analyses on a sorted CSR matrix with shared structures.

    Returns ``(block, bandwidth, locality, access, csc)`` where ``csc`` is the
    (cached) CSC conversion reused across batch iterations by the caller.
    Timings are measured by the caller.
    """
    block = analyze_block_structure(A_csr_sorted, block_sizes,
                                    _rows=rows, _cols=cols)
    bandwidth = analyze_bandwidth(A_csr_sorted, _rows=rows, _cols=cols)
    A_csc = A_csr_sorted.tocsc()
    if not A_csc.has_sorted_indices:
        A_csc.sort_indices()
    locality = analyze_locality(A_csr_sorted, _csr=A_csr_sorted, _csc=A_csc)
    access = analyze_access_distances(A_csr_sorted)
    return block, bandwidth, locality, access, A_csc


@njit(cache=True)
def _sort_block_ids_inplace(block_ids):
    block_ids.sort()


@njit(cache=True)
def _block_stats_from_sorted(sorted_ids, block_cols):
    """Single-pass distinct + per-block-row stats from sorted block ids.

    Replicates ``np.unique`` + second ``np.unique(//block_cols)`` exactly:
    ``distinct`` = number of distinct block ids,
    ``max_row``  = max distinct blocks in any non-empty block row,
    ``avg_row``  = distinct / num_non_empty_block_rows.
    """
    nnz = sorted_ids.shape[0]
    if nnz == 0:
        return 0, 0, 0.0
    distinct = 1
    cur_br = sorted_ids[0] // block_cols
    cur_cnt = 1
    max_cnt = 1
    num_rows = 1
    prev = sorted_ids[0]
    for i in range(1, nnz):
        sid = sorted_ids[i]
        if sid == prev:
            continue
        distinct += 1
        br = sid // block_cols
        if br == cur_br:
            cur_cnt += 1
        else:
            if cur_cnt > max_cnt:
                max_cnt = cur_cnt
            cur_br = br
            cur_cnt = 1
            num_rows += 1
        prev = sid
    if cur_cnt > max_cnt:
        max_cnt = cur_cnt
    return distinct, max_cnt, float(distinct) / float(num_rows)


@njit(cache=True)
def _bandwidth_from_rows_cols(rows, cols):
    """Single-pass min/max/sum-abs of (col-row) without temp arrays."""
    nnz = rows.shape[0]
    if nnz == 0:
        return 0, 0, 0.0
    mn = cols[0] - rows[0]
    mx = mn
    s = 0.0
    for i in range(nnz):
        d = cols[i] - rows[i]
        if d < mn:
            mn = d
        if d > mx:
            mx = d
        s += d if d >= 0 else -d
    return mn, mx, s


@njit(cache=True, parallel=True)
def _rows_cols_from_csr(indptr, indices):
    """Expand CSR structure to per-nnz row and column arrays (row-major).

    Parallel over rows: row ``r`` owns the disjoint output slice
    ``[indptr[r], indptr[r+1])``, so concurrent writes never overlap.
    """
    nnz = indices.shape[0]
    rows = np.empty(nnz, dtype=np.int64)
    cols = np.empty(nnz, dtype=np.int64)
    m = indptr.shape[0] - 1
    for r in prange(m):
        s = indptr[r]
        e = indptr[r + 1]
        for k in range(s, e):
            rows[k] = r
            cols[k] = indices[k]
    return rows, cols


@njit(cache=True, parallel=True)
def _csr_row_profile(indptr, indices, deg_out, spread_out):
    """Fill per-row ``deg`` / ``spread`` arrays directly from CSR.

    Parallel over rows; each iteration writes only its own ``deg_out[r]`` /
    ``spread_out[r]`` slot, so no reduction or atomics are needed. All
    aggregation (sums, means, maxima) happens in NumPy *outside* the kernel.
    Empty rows get ``spread = -1`` as a sentinel so they can be masked out.
    """
    m = indptr.shape[0] - 1
    for r in prange(m):
        s = indptr[r]
        e = indptr[r + 1]
        d = e - s
        deg_out[r] = d
        if d == 0:
            spread_out[r] = -1
            continue
        mn = indices[s]
        mx = indices[s]
        for k in range(s + 1, e):
            c = indices[k]
            if c < mn:
                mn = c
            elif c > mx:
                mx = c
        spread_out[r] = mx - mn


@njit(cache=True)
def _csc_col_stats(indptr, indices, num_cols):
    """Column stats directly from CSC (no COO copy).

    Returns (consecutive_pairs, total_pairs, num_nonempty_cols, num_empty_cols,
    avg_col_spread, max_col_spread).
    """
    consec = 0
    total_pairs = 0
    nonempty = 0
    sum_spread = 0.0
    max_spread = 0
    for c in range(num_cols):
        s = indptr[c]
        e = indptr[c + 1]
        d = e - s
        if d == 0:
            continue
        nonempty += 1
        total_pairs += d - 1
        mn = indices[s]
        mx = indices[s]
        prev = indices[s]
        for k in range(s + 1, e):
            r = indices[k]
            if r == prev + 1:
                consec += 1
            if r < mn:
                mn = r
            elif r > mx:
                mx = r
            prev = r
        spread = mx - mn
        sum_spread += spread
        if spread > max_spread:
            max_spread = spread
    avg_spread = sum_spread / nonempty if nonempty > 0 else 0.0
    return (consec, total_pairs, nonempty, num_cols - nonempty,
            avg_spread, max_spread)


@njit(cache=True)
def _count_distinct_sorted(sorted_ids):
    """Count distinct values in a sorted int64 array (0 for empty)."""
    n = sorted_ids.shape[0]
    if n == 0:
        return 0
    c = 1
    prev = sorted_ids[0]
    for i in range(1, n):
        v = sorted_ids[i]
        if v != prev:
            c += 1
            prev = v
    return c


def analyze_block_structure(A_scipy, block_sizes=None, _rows=None, _cols=None):
    """
    Analyze block structure at multiple block sizes.

    Args:
        A_scipy: Scipy sparse matrix
        block_sizes: List of block sizes to analyze (default: powers of 2 from 4 to 128)
        _rows/_cols: optional precomputed per-nnz row/col arrays (same order for
            every block size). When omitted they are derived once from CSR.

    Returns:
        List of dictionaries with block analysis results
    """
    if block_sizes is None:
        block_sizes = [4, 8, 16, 32, 64, 128]

    m, n = A_scipy.shape

    # Extract indices once for all block sizes
    if _rows is None or _cols is None:
        if isinstance(A_scipy, coo_matrix):
            rows, cols = A_scipy.row, A_scipy.col
        else:
            _csrm = A_scipy.tocsr() if not isinstance(A_scipy, csr_matrix) else A_scipy
            if not _csrm.has_sorted_indices:
                _csrm.sort_indices()
            rows, cols = _rows_cols_from_csr(_csrm.indptr, _csrm.indices)
    else:
        rows, cols = _rows, _cols
        nnz_ref = A_scipy.nnz if hasattr(A_scipy, 'nnz') else len(rows)
    nnz = A_scipy.nnz if hasattr(A_scipy, 'nnz') else len(rows)

    block_analysis = []

    for bs in block_sizes:
        # Calculate number of block rows and columns
        block_rows = (m + bs - 1) // bs
        block_cols = (n + bs - 1) // bs
        total_blocks = block_rows * block_cols

        # Compute block indices using numpy vectorization
        # Note: block_ids can be large, so ensure we use int64 if needed,
        # but python handles large ints automatically.
        block_ids = (rows // bs).astype(np.int64, copy=False) * block_cols + (cols // bs)
        _sort_block_ids_inplace(block_ids)
        nonzero_blocks, max_blocks_per_row, avg_blocks_per_row = \
            _block_stats_from_sorted(block_ids, np.int64(block_cols))

        # Calculate density within nonzero blocks (efficiency of BSR)
        # total nonzero / total nonzero block area
        total_bsr_elements = nonzero_blocks * bs * bs
        block_density = nnz / total_bsr_elements if total_bsr_elements > 0 else 0

        block_info = {
            "block_size": bs,
            "block_rows": block_rows,
            "block_cols": block_cols,
            "total_blocks": total_blocks,
            "nonzero_blocks": int(nonzero_blocks),
            "block_density": block_density,
            "max_blocks_per_row": int(max_blocks_per_row),
            "avg_blocks_per_row": float(avg_blocks_per_row)
        }

        block_analysis.append(block_info)

    return block_analysis

def analyze_bandwidth(A_scipy, _rows=None, _cols=None):
    """
    Calculate bandwidth metrics for a sparse matrix.

    Args:
        A_scipy: Scipy sparse matrix
        _rows/_cols: optional precomputed per-nnz row/col arrays.

    Returns:
        Dictionary with bandwidth metrics
    """
    if _rows is None or _cols is None:
        if isinstance(A_scipy, coo_matrix):
            rows, cols = A_scipy.row, A_scipy.col
        else:
            _csrm = A_scipy.tocsr() if not isinstance(A_scipy, csr_matrix) else A_scipy
            if not _csrm.has_sorted_indices:
                _csrm.sort_indices()
            rows, cols = _rows_cols_from_csr(_csrm.indptr, _csrm.indices)
    else:
        rows, cols = _rows, _cols

    if len(rows) == 0:
        return {
            "bandwidth_lower": 0,
            "bandwidth_upper": 0,
            "bandwidth_total": 0,
            "bandwidth_avg": 0.0
        }

    # Bandwidth definitions (single pass, no temp diff arrays):
    # Lower bandwidth: max(i - j) for i > j  => max(-diffs) where diffs < 0
    # Upper bandwidth: max(j - i) for j > i  => max(diffs) where diffs > 0
    min_diff, max_diff, sum_abs = _bandwidth_from_rows_cols(
        np.ascontiguousarray(rows), np.ascontiguousarray(cols))

    bw_lower = abs(min_diff) if min_diff < 0 else 0
    bw_upper = max_diff if max_diff > 0 else 0
    # Alternative definition: max(|i-j|)
    max_dist = -min_diff if (-min_diff) > max_diff else max_diff

    # Average distance from diagonal
    avg_dist = float(sum_abs) / len(rows)
    
    return {
        "bandwidth_lower": int(bw_lower),
        "bandwidth_upper": int(bw_upper),
        "bandwidth_max": int(max_dist), # Often called just "bandwidth"
        "bandwidth_avg": float(avg_dist)
    }

import functools

try:
    from numba import njit
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False


def _make_reuse_distance_numba():
    """Build and return numba-jitted reuse distance kernel."""
    @njit(cache=True)
    def _compute_reuse(indices, n_cols):
        nnz = len(indices)
        tree_size = nnz + 2  # 1-indexed Fenwick tree

        tree = np.zeros(tree_size, dtype=np.int64)
        last_seen = -np.ones(n_cols, dtype=np.int64)  # -1 = not seen
        reuse_dists = np.empty(nnz, dtype=np.int64)
        rd_count = 0
        cold_misses = 0

        for pos_0 in range(nnz):
            col = indices[pos_0]
            pos = pos_0 + 1  # 1-indexed

            prev = last_seen[col]
            if prev != -1:
                # prefix(pos - 1) - prefix(prev)
                rd = np.int64(0)
                i = pos - 1
                while i > 0:
                    rd += tree[i]
                    i -= i & (-i)
                i = prev
                while i > 0:
                    rd -= tree[i]
                    i -= i & (-i)
                reuse_dists[rd_count] = rd
                rd_count += 1
                # remove old marker
                i = prev
                while i < tree_size:
                    tree[i] -= 1
                    i += i & (-i)
            else:
                cold_misses += 1

            # place marker at current position
            i = pos
            while i < tree_size:
                tree[i] += 1
                i += i & (-i)
            last_seen[col] = pos

        return reuse_dists[:rd_count], cold_misses

    return _compute_reuse


def _reuse_distance_python(indices, n_cols):
    """Pure-python fallback for reuse distance (slow for large nnz)."""
    nnz = len(indices)
    tree_size = nnz + 2
    tree = np.zeros(tree_size, dtype=np.int64)

    def _update(i, delta):
        while i < tree_size:
            tree[i] += delta
            i += i & (-i)

    def _prefix(i):
        s = 0
        while i > 0:
            s += tree[i]
            i -= i & (-i)
        return s

    last_seen = {}
    reuse_distances = []
    cold_misses = 0

    for pos_0 in range(nnz):
        col = int(indices[pos_0])
        pos = pos_0 + 1

        if col in last_seen:
            prev = last_seen[col]
            rd = _prefix(pos - 1) - _prefix(prev)
            reuse_distances.append(rd)
            _update(prev, -1)
        else:
            cold_misses += 1

        _update(pos, 1)
        last_seen[col] = pos

    if reuse_distances:
        return np.array(reuse_distances, dtype=np.int64), cold_misses
    return np.empty(0, dtype=np.int64), cold_misses


@functools.lru_cache(maxsize=1)
def _get_reuse_kernel():
    """Return the best available reuse-distance kernel (cached after first call)."""
    if _HAS_NUMBA:
        return _make_reuse_distance_numba()
    return _reuse_distance_python


def _array_stats(arr):
    """Compute mean/median/max/std for a numeric array, or zeros if empty."""
    if len(arr) == 0:
        return 0.0, 0.0, 0, 0.0
    a = np.asarray(arr)
    # Exact same values as np.mean/median/max/std, but the median avoids a
    # full sort via np.partition (O(n) selection instead of O(n log n)).
    mean = float(np.mean(a))
    mx = int(np.max(a))
    std = float(np.std(a))
    n = a.size
    if n % 2 == 1:
        med = float(np.partition(a, n // 2)[n // 2])
    else:
        lo = np.partition(a, n // 2 - 1)[n // 2 - 1]
        hi = np.partition(a, n // 2)[n // 2]
        med = float((lo + hi) / 2.0)
    return mean, med, mx, std


def analyze_access_distances(A_scipy, _csr=None):
    """
    Compute reuse distance and index distance statistics from the CSR access stream.

    Reuse distance: number of distinct column indices accessed between two
    consecutive accesses to the same column. Captures temporal locality
    (cache reuse of the x-vector in SpMV/SpMM).

    Index distance: absolute difference between consecutive column indices
    in the CSR row-by-row access stream. Captures spatial locality (cache
    line reuse).

    Args:
        A_scipy: Scipy sparse matrix
        _csr: optional precomputed sorted CSR matrix.

    Returns:
        Dictionary with reuse distance and index distance statistics.
    """
    A_csr = _csr if _csr is not None else A_scipy.tocsr()
    if not A_csr.has_sorted_indices:
        A_csr.sort_indices()

    indices = A_csr.indices  # full column-index access stream in CSR order
    nnz = len(indices)

    if nnz == 0:
        return {
            "reuse_distance_mean": 0.0,
            "reuse_distance_median": 0.0,
            "reuse_distance_max": 0,
            "reuse_distance_std": 0.0,
            "reuse_distance_count": 0,
            "reuse_distance_cold_misses": 0,
            "index_distance_mean": 0.0,
            "index_distance_median": 0.0,
            "index_distance_max": 0,
            "index_distance_std": 0.0,
        }

    indices_i64 = indices.astype(np.int64)

    # Index distance: |col[i+1] - col[i]| across full CSR stream
    idx_dists = np.abs(np.diff(indices_i64))

    # Reuse distance via Fenwick (BIT) tree – O(nnz log n)
    n_cols = int(A_csr.shape[1])
    kernel = _get_reuse_kernel()
    rd_arr, cold_misses = kernel(indices_i64, n_cols)

    rd_mean, rd_median, rd_max, rd_std = _array_stats(rd_arr)
    id_mean, id_median, id_max, id_std = _array_stats(idx_dists)

    return {
        "reuse_distance_mean": rd_mean,
        "reuse_distance_median": rd_median,
        "reuse_distance_max": rd_max,
        "reuse_distance_std": rd_std,
        "reuse_distance_count": len(rd_arr),
        "reuse_distance_cold_misses": int(cold_misses),
        "index_distance_mean": id_mean,
        "index_distance_median": id_median,
        "index_distance_max": id_max,
        "index_distance_std": id_std,
    }


def analyze_locality(A_scipy, _csr=None, _csc=None):
    """
    Calculate locality metrics.

    Args:
        A_scipy: Scipy sparse matrix
        _csr/_csc: optional precomputed sorted CSR / CSC matrices (shared with
            the caller to avoid repeated tocsr/tocsc conversions).

    Returns:
        Dictionary with locality metrics
    """
    # Convert to CSR for row-based locality analysis (shared when available)
    A_csr = _csr if _csr is not None else A_scipy.tocsr()
    m, n = A_csr.shape

    if not A_csr.has_sorted_indices:
        A_csr.sort_indices()

    indices = A_csr.indices
    indptr = A_csr.indptr

    # Rows with nonzeros
    row_nnz = np.diff(indptr)
    non_empty_rows = row_nnz > 0

    if _NUMBA:
        deg_out = np.empty(m, dtype=np.int64)
        spread_out = np.empty(m, dtype=np.int64)
        _csr_row_profile(indptr, indices, deg_out, spread_out)
        row_spreads = spread_out[non_empty_rows]
    else:
        # Get start and end indices for non-empty rows (indices sorted: min
        # first, max last)
        starts = indptr[:-1][non_empty_rows]
        ends = indptr[1:][non_empty_rows] - 1

        # Get min and max column indices
        min_cols = indices[starts]
        max_cols = indices[ends]

        row_spreads = max_cols - min_cols

    # Profile: sum of row spreads (envelope size)
    profile = np.sum(row_spreads)

    # Average row spread
    avg_row_spread = np.mean(row_spreads) if len(row_spreads) > 0 else 0

    # Row NNZ statistics (number of nonzeros per row)
    max_nnz_per_row = int(np.max(row_nnz)) if len(row_nnz) > 0 else 0
    avg_nnz_per_row = float(np.mean(row_nnz)) if len(row_nnz) > 0 else 0.0

    # Max and average row spread (only for non-empty rows)
    max_row_spread = int(np.max(row_spreads)) if len(row_spreads) > 0 else 0

    # ========== Vertical Locality Metrics ==========
    # Convert to CSC to analyze column-wise (vertical) patterns
    A_csc = _csc if _csc is not None else A_csr.tocsc()
    csc_indptr = A_csc.indptr
    csc_indices = A_csc.indices  # Row indices for each column

    if _NUMBA:
        (consecutive_vertical_pairs, total_vertical_pairs, num_nonempty_cols,
         num_empty_cols, avg_col_spread, max_col_spread) = _csc_col_stats(
            csc_indptr, csc_indices, int(A_csc.shape[1]))
        vertical_adjacency_ratio = (
            float(consecutive_vertical_pairs) / float(total_vertical_pairs)
            if total_vertical_pairs > 0 else 0.0)
    else:
        # Column NNZ statistics
        col_nnz = np.diff(csc_indptr)
        non_empty_cols = col_nnz > 0
        num_empty_cols = int(A_csc.shape[1] - np.sum(non_empty_cols))

        # Calculate vertical adjacency: count consecutive row indices per column
        # Vectorized approach to avoid looping over columns, which can be slow.
        # We find where the difference between consecutive row indices is 1.
        # This must not happen across column boundaries.

        # Find the difference between each element and the next in csc_indices
        vertical_diffs = np.diff(csc_indices)

        # Identify column boundaries in the diff array. A new column starts
        # at every index pointed to by csc_indptr.
        col_boundary_indices = csc_indptr[1:-1] - 1
        # Filter to valid diff indices: skip empty leading columns (>= 0)
        # and trailing columns (< len(vertical_diffs))
        valid = (col_boundary_indices >= 0) & (col_boundary_indices < len(vertical_diffs))
        col_boundary_indices = col_boundary_indices[valid]
        vertical_diffs[col_boundary_indices] = -1 # Invalidate diffs at boundaries

        # Vertical adjacency ratio: fraction of adjacent pairs that are consecutive
        consecutive_vertical_pairs = np.sum(vertical_diffs == 1)
        total_vertical_pairs = A_csc.nnz - int(np.sum(non_empty_cols)) # Total pairs is nnz - num_non_empty_cols
        vertical_adjacency_ratio = (consecutive_vertical_pairs / total_vertical_pairs if total_vertical_pairs > 0 else 0.0)

        # Column spread statistics (similar to row spread but for columns)
        col_starts = csc_indptr[:-1][non_empty_cols]
        col_ends = csc_indptr[1:][non_empty_cols] - 1
        min_rows = csc_indices[col_starts]
        max_rows = csc_indices[col_ends]
        col_spreads = max_rows - min_rows

        avg_col_spread = float(np.mean(col_spreads)) if len(col_spreads) > 0 else 0.0
        max_col_spread = int(np.max(col_spreads)) if len(col_spreads) > 0 else 0

    return {
        "profile": int(profile),
        "avg_row_spread": float(avg_row_spread),
        "max_row_spread": max_row_spread,
        "max_nnz_per_row": max_nnz_per_row,
        "avg_nnz_per_row": avg_nnz_per_row,
        "num_empty_rows": int(m - np.sum(non_empty_rows)),
        # Vertical locality metrics
        "consecutive_vertical_pairs": int(consecutive_vertical_pairs),
        "total_vertical_pairs": int(total_vertical_pairs),
        "vertical_adjacency_ratio": float(vertical_adjacency_ratio),
        "avg_col_spread": float(avg_col_spread) if not isinstance(avg_col_spread, float) else avg_col_spread,
        "max_col_spread": int(max_col_spread),
        "num_empty_cols": int(num_empty_cols)
    }
