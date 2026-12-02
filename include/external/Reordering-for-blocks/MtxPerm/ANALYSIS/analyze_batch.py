#!/usr/bin/env python3
"""Batch analysis: load a matrix ONCE, analyze N permutations (L1 speedup)."""
import sys
import json
import argparse
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import load_permutation_file

from analysis_utils import (
    load_base_coo,
    build_csr_from_coo,
    apply_permutation_coo,
    analyze_block_structure,
    analyze_bandwidth,
    analyze_locality,
    analyze_access_distances,
    _rows_cols_from_csr,
    _get_reuse_kernel,
    _sort_block_ids_inplace,
    _block_stats_from_sorted,
    _bandwidth_from_rows_cols,
)


def _parse_perm_specs(args):
    """Return [(label, perm_path)]."""
    specs = []
    if args.perm_spec:
        for chunk in args.perm_spec.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            if ":" in chunk:
                label, path = chunk.split(":", 1)
            else:
                label = Path(chunk).stem
                path = chunk
            specs.append((label.strip(), path.strip()))
    if args.perm:
        labels = args.perm_label or []
        for i, p in enumerate(args.perm):
            label = labels[i] if i < len(labels) else Path(p).stem
            specs.append((label, p))
    if not specs and not args.no_perm:
        raise ValueError("No permutations: use --perm-spec/--perm or --no-perm")
    return specs

def main():
    parser = argparse.ArgumentParser(description="Batch analysis (L1+L2)")
    parser.add_argument("matrix", help="Path to Matrix Market file")
    parser.add_argument("--perm-spec", default=None,
                        help="Comma-separated label:path,label:path list")
    parser.add_argument("--perm", action="append", default=None)
    parser.add_argument("--perm-label", action="append", default=None)
    parser.add_argument("--no-perm", action="store_true")
    parser.add_argument("--perm-type", choices=["ROW", "SYMMETRIC", "ASYMMETRIC"],
                        default="ROW")
    parser.add_argument("--block-sizes", "-b", type=int, nargs="+", default=None)
    parser.add_argument("--base-perm", default=None)
    parser.add_argument("--base-perm-type", choices=["ROW", "SYMMETRIC", "ASYMMETRIC"],
                        default="SYMMETRIC")
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args()

    block_sizes = args.block_sizes or [4, 8, 16, 32, 64, 128]
    specs = _parse_perm_specs(args)
    if args.no_perm:
        specs = [(None, None)] + specs

    try:
        t_load0 = time.perf_counter()
        print(f"Loading matrix: {args.matrix}...", file=sys.stderr)
        base_rows, base_cols, m, n, base_nnz = load_base_coo(args.matrix)
        base_shape = (m, n)

        if args.base_perm:
            brow, bcol = load_permutation_file(args.base_perm, args.base_perm_type)
            base_rows, base_cols = apply_permutation_coo(
                base_rows, base_cols, brow, bcol, m, n, args.base_perm_type)
        loading_ms = (time.perf_counter() - t_load0) * 1000

        print("Warming up kernels...", file=sys.stderr)
        _sort_block_ids_inplace(np.array([2, 1, 2], dtype=np.int64))
        _block_stats_from_sorted(np.array([0, 1, 1], dtype=np.int64), np.int64(2))
        _bandwidth_from_rows_cols(np.array([0, 1], dtype=np.int64),
                                  np.array([1, 0], dtype=np.int64))
        _rows_cols_from_csr(np.array([0, 1, 2], dtype=np.int32),
                            np.array([0, 0], dtype=np.int32))
        try:
            _get_reuse_kernel()(np.array([0, 0], dtype=np.int64), 1)
        except Exception:
            pass

        perm_cache = {}
        indent = 2 if args.pretty else None
        for label, perm_path in specs:
            t_perm0 = time.perf_counter()
            if perm_path:
                if perm_path in perm_cache:
                    row_perm, col_perm = perm_cache[perm_path]
                else:
                    row_perm, col_perm = load_permutation_file(perm_path, args.perm_type)
                    perm_cache[perm_path] = (row_perm, col_perm)
                pr, pc = apply_permutation_coo(
                    base_rows, base_cols, row_perm, col_perm, m, n, args.perm_type)
            else:
                pr, pc = base_rows, base_cols
            A_csr = build_csr_from_coo(pr, pc, m, n)
            permute_ms = (time.perf_counter() - t_perm0) * 1000

            nnz = A_csr.nnz
            results = {
                "time_loading_ms": loading_ms + permute_ms,
                "matrix": str(Path(args.matrix).name),
                "rows": m,
                "cols": n,
                "nnz": nnz,
                "density": nnz / (m * n) if m * n > 0 else 0,
                "permutation": perm_path if perm_path else "None",
                "perm_type": args.perm_type,
                "perm_label": label,
                "base_permutation": args.base_perm if args.base_perm else "None",
                "base_perm_type": args.base_perm_type,
            }

            rows, cols = _rows_cols_from_csr(A_csr.indptr, A_csr.indices)

            print(f"Analyzing block structure [{label}]...", file=sys.stderr)
            t0 = time.perf_counter()
            results["block_analysis"] = analyze_block_structure(
                A_csr, block_sizes, _rows=rows, _cols=cols)
            results["time_block_analysis_ms"] = (time.perf_counter() - t0) * 1000

            print(f"Analyzing bandwidth [{label}]...", file=sys.stderr)
            t0 = time.perf_counter()
            results["bandwidth"] = analyze_bandwidth(A_csr, _rows=rows, _cols=cols)
            results["time_bandwidth_analysis_ms"] = (time.perf_counter() - t0) * 1000

            print(f"Analyzing locality [{label}]...", file=sys.stderr)
            t0 = time.perf_counter()
            A_csc = A_csr.tocsc()
            if not A_csc.has_sorted_indices:
                A_csc.sort_indices()
            results["locality"] = analyze_locality(A_csr, _csr=A_csr, _csc=A_csc)
            results["time_locality_analysis_ms"] = (time.perf_counter() - t0) * 1000

            print(f"Analyzing access distances [{label}]...", file=sys.stderr)
            t0 = time.perf_counter()
            results["access_distances"] = analyze_access_distances(A_csr, _csr=A_csr)
            results["time_access_distances_ms"] = (time.perf_counter() - t0) * 1000

            results["total_analysis_time_ms"] = loading_ms + permute_ms + (
                results["time_block_analysis_ms"]
                + results["time_bandwidth_analysis_ms"]
                + results["time_locality_analysis_ms"]
                + results["time_access_distances_ms"]
            )
            print(json.dumps(results, indent=indent), flush=True)

        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
