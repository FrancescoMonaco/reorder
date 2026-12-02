#!/usr/bin/env python3
"""
Analyze partitioning metrics (edge cut + imbalance) for contiguous k-blocks
derived from a permutation file.

Given a permuted matrix, rows/columns are split into k contiguous blocks of
size ceil(n/k) (last block may be smaller). For each block we count the
number of nonzeros whose row and column both fall in that block (internal)
vs. crossing block boundaries (edge cut). Imbalance is reported as the
ratio of the largest block's nonzero count to the average.
"""
import sys
import json
import csv
import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils import load_and_permute_matrix


def partition_metrics(A, k):
    m, n = A.shape
    A = A.tocsr()
    rows = A.row if hasattr(A, "row") else None
    # work on COO
    coo = A.tocoo()
    r = np.asarray(coo.row, dtype=np.int64)
    c = np.asarray(coo.col, dtype=np.int64)
    if m == 0 or n == 0:
        return {"k": k, "edge_cut": 0, "edge_cut_ratio": 0.0,
                "max_block_nnz": 0, "avg_block_nnz": 0.0,
                "imbalance": 0.0, "block_nnz": []}
    # contiguous block size
    rb = (m + k - 1) // k
    cb = (n + k - 1) // k
    row_block = np.minimum(r // rb, k - 1)
    col_block = np.minimum(c // cb, k - 1)
    cross = row_block != col_block
    edge_cut = int(np.count_nonzero(cross))
    # per-block nnz counts (by row block, for row-balance; also combined)
    # block nnz count = number of nonzeros whose row block == b (row balance)
    row_block_counts = np.bincount(row_block, minlength=k).astype(np.int64)
    # combined "tile" nnz: count nonzeros per (row_block, col_block) pair
    tile = row_block * k + col_block
    tile_counts = np.bincount(tile, minlength=k * k).astype(np.int64)
    internal = int(np.sum(tile_counts.reshape(k, k).diagonal()))
    avg = float(A.nnz) / float(k) if k > 0 else 0.0
    maxb = int(row_block_counts.max()) if k > 0 else 0
    imbalance = (maxb / avg) if avg > 0 else 0.0
    return {
        "k": int(k),
        "block_size_rows": int(rb),
        "block_size_cols": int(cb),
        "nnz": int(A.nnz),
        "edge_cut": edge_cut,
        "edge_cut_ratio": float(edge_cut) / float(A.nnz) if A.nnz > 0 else 0.0,
        "internal_nnz": internal,
        "max_row_block_nnz": maxb,
        "avg_row_block_nnz": avg,
        "imbalance": float(imbalance),
        "row_block_nnz": row_block_counts.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description="Partition (edge cut + imbalance) for contiguous k-blocks from a perm")
    parser.add_argument("matrix", help="Path to Matrix Market file")
    parser.add_argument("--perm", help="Path to permutation file")
    parser.add_argument("--perm-type", choices=["ROW", "SYMMETRIC", "ASYMMETRIC"], default="ROW")
    parser.add_argument("--k", type=int, default=8, help="Number of contiguous blocks")
    parser.add_argument("--output", "-o", help="Output CSV/JSON file")
    parser.add_argument("--pretty", action="store_true")
    args = parser.parse_args()

    A = load_and_permute_matrix(args.matrix, args.perm, args.perm_type)
    res = partition_metrics(A, args.k)
    res["matrix"] = str(Path(args.matrix).name)
    res["perm"] = args.perm if args.perm else "None"
    res["perm_type"] = args.perm_type

    if args.output:
        p = Path(args.output)
        # append CSV row
        flat = res.copy()
        flat["row_block_nnz"] = ";".join(str(x) for x in flat["row_block_nnz"])
        exists = p.exists() and p.stat().st_size > 0
        with open(p, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(flat.keys()))
            if not exists:
                w.writeheader()
            w.writerow(flat)
        print(f"Results written to {p}", file=sys.stderr)
    else:
        print(json.dumps(res, indent=2 if args.pretty else None))
    return 0


if __name__ == "__main__":
    sys.exit(main())