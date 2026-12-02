#!/usr/bin/env python3
"""
CLUB & HALO reordering CLI wrapper.

Loads a Matrix Market file, runs one of the C++ CLUB / HALO implementations
(see TECHNIQUE below; default "classic" = two-sided alternating reordering),
and writes the resulting permutation as a 1-based .perm file.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse

sys.path.append(str(Path(__file__).resolve().parents[2]))
sys.path.append(str(Path(__file__).resolve().parents[5]))

from MtxPerm.utils import save_permutation, save_two_sided_permutation

try:
    from CLUB._reorder_impl import (
        reorder2,
        multilevel_mask,
        hybrid,
        halo,
        halo_partition,
    )
except ImportError as exc:
    print(
        "Error: could not import CLUB._reorder_impl. "
        "Build the CMake target before running CLUB/reorder.py.",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc

# Reordering technique to use. One of:
#   "classic"     - two-sided alternating reordering (reorder2) [default]
#   "multilevel"  - multi-resolution sketch (list of window sizes) +
#                   lexicographic clustering (multilevel_mask)
#   "hybrid"      - 3-stage hybrid reordering (reorder_hybrid): IDF-filtered
#                   MinHash micro-clustering + weighted bipartite macro-RCM +
#                   SIMD Jaccard slab packing.
#   "halo"        - HALO-Block (Algorithm 1): hub-decoupled Bottom-K priority
#                   sketching + wavefront traversal + size-scaled Best-Fit
#                   multi-stripe packing. Writes 1-line perm when row==col perm
#                   on square matrices, otherwise a 2-line (row, col) perm file.
#   "halo-part"   - HALO-Part (Algorithm 2): Bottom-K Max-Affinity Community
#                   Ordering + dyadic live-gain FM bisection + cut-guarded
#                   nonzero equilibration.
TECHNIQUE = "classic"


def _save_and_report_halo(
    tag: str,
    out: dict,
    matrix_shape: tuple[int, int],
    output_path: Path,
    t0: float,
    verbose: bool,
) -> None:
    row_perm = np.asarray(out["row_perm"])
    col_perm = np.asarray(out["col_perm"]) if len(out["col_perm"]) else None
    if len(row_perm) != matrix_shape[0]:
        raise RuntimeError(
            f"Row perm length ({len(row_perm)}) does not match rows ({matrix_shape[0]})"
        )
    if col_perm is not None and len(col_perm) != matrix_shape[1]:
        raise RuntimeError(
            f"Col perm length ({len(col_perm)}) does not match cols ({matrix_shape[1]})"
        )
    if (
        matrix_shape[0] == matrix_shape[1]
        and col_perm is not None
        and np.array_equal(row_perm, col_perm)
    ):
        col_perm = None
    save_two_sided_permutation(output_path, row_perm, col_perm)
    reorder_ms = (time.perf_counter() - t0) * 1000
    print(f"<Timer>[reordering] {reorder_ms:.6f} ms")
    print(
        f"[{tag}] tau_row={out['tau_row']} tau_col={out['tau_col']} "
        f"core_rows={out['n_core_rows']} core_cols={out['n_core_cols']} "
        f"ntiles={out['ntiles']} min_blocks={out['min_tile_blocks']} "
        f"psi={out['psi']:.4f} delta_hw={out['delta_hw']:.4f} "
        f"sketch_ms={out['sketch_ms']:.2f} wave_ms={out['wave_ms']:.2f} "
        f"pack_ms={out['pack_ms']:.2f} cpp_ms={out['endtoend_ms']:.2f}"
    )
    if verbose:
        print(f"Permutation saved to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate CLUB / HALO reordering permutation for sparse matrices",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("matrix_path", help="Path to Matrix Market file")
    parser.add_argument("output_path", help="Path to save permutation file")
    parser.add_argument("--w", type=int, default=4, help="Sketch window size (CLUB)")
    parser.add_argument(
        "--max-iters",
        type=int,
        default=4,
        help="Maximum number of alternating row/column passes (CLUB classic)",
    )
    parser.add_argument(
        "--technique",
        type=str,
        default=None,
        choices=["classic", "multilevel", "hybrid", "halo", "halo-part"],
        help=(
            "Reordering technique to use. Overrides TECHNIQUE: "
            "'classic', 'multilevel', 'hybrid', 'halo' (Algorithm 1 HALO-Block), "
            "or 'halo-part' (Algorithm 2 HALO-Part)."
        ),
    )
    parser.add_argument(
        "--w-block",
        type=int,
        default=4,
        help="Micro-cluster block size W_block for 'hybrid'",
    )
    parser.add_argument(
        "--lookahead",
        type=int,
        default=None,
        help="Lookahead window (default: 64 for 'hybrid', 16 for 'halo' GuardedSPA)",
    )
    parser.add_argument(
        "--hub-frac",
        type=float,
        default=None,
        help=(
            "Top-fraction hub cutoff (default: 0.05 for 'hybrid', 0.005 for "
            "'halo'/'halo-part'; set 0.0 to disable hub filtering in HALO)"
        ),
    )

    # ---- HALO / HALO-Part unified parameters (Plan.md Section 5) ----
    parser.add_argument(
        "--b",
        type=int,
        default=8,
        choices=[4, 8, 16],
        help="HALO hardware tile dimension b (power of two)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=8,
        choices=[4, 8, 16, 32],
        help="HALO Bottom-K sketch capacity K",
    )
    parser.add_argument(
        "--sketch-type",
        type=str,
        default="BottomKFractional",
        choices=[
            "BottomKFractional",
            "BottomKUnweighted",
            "Sketch128Legacy",
            "None",
            "fractional",
            "unweighted",
            "sketch128",
            "none",
        ],
        help="HALO sketch oracle type (Algorithm 1 & 2 / Ablation 1)",
    )
    parser.add_argument(
        "--pack-mode",
        type=str,
        default="BottomKBestFit",
        choices=[
            "BottomKBestFit",
            "GuardedSPA",
            "ExactSPABestFit",
            "None",
            "bottomk",
            "guarded_spa",
            "exact_spa",
            "none",
        ],
        help="HALO stripe packing mode (Algorithm 1 / Ablation 3)",
    )
    parser.add_argument(
        "--m-open",
        type=int,
        default=16,
        help="HALO Best-Fit open stripe pool size M_open (1..64)",
    )
    parser.add_argument(
        "--open-theta",
        type=float,
        default=0.15,
        help="HALO occupancy-scaled open-stripe threshold theta / (|R| + 1)",
    )
    parser.add_argument(
        "--score-by-jaccard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Score Best-Fit stripes by normalized Jaccard W_I/W_U (vs raw W_I)",
    )
    parser.add_argument(
        "--precompress-tiles",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Stage-2 stripe-coherent column tile refinement in HALO-Block",
    )
    parser.add_argument(
        "--lambda-guard",
        type=float,
        default=0.5,
        help="HALO GuardedSPA slack lambda in [0,1]",
    )
    parser.add_argument(
        "--part-levels",
        type=int,
        default=6,
        help="HALO-Part dyadic bisection depth L (k = 2^L blocks)",
    )
    parser.add_argument(
        "--fm-passes",
        type=int,
        default=5,
        help="HALO-Part FM refinement passes per level (0 = Affinity Order Only)",
    )
    parser.add_argument(
        "--part-eps",
        type=float,
        default=0.05,
        help="HALO-Part target overall nonzero imbalance epsilon",
    )
    parser.add_argument(
        "--max-bal-penalty",
        type=int,
        default=6,
        help="HALO-Part max cut penalty allowed in Phase-B equilibration (<0 disables Phase-B)",
    )
    parser.add_argument(
        "--strict-nnz-balance",
        action="store_true",
        default=False,
        help="HALO-Part legacy unguarded Phase-B equilibration (min_g=-100000, Ablation 5)",
    )
    parser.add_argument(
        "--symmetric",
        action="store_true",
        default=False,
        help="Trust caller that square matrix is structurally symmetric (skip exact check)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0x243F6A8885A308D3,
        help="64-bit hash seed for HALO priority sketches",
    )

    # ---- Legacy CLI aliases kept so existing SbatchMan YAMLs stay compatible ----
    parser.add_argument(
        "--use-bottomk-pack",
        action="store_true",
        default=False,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--bottomk-m-open",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--fractional-weights",
        action="store_true",
        default=False,
        help=argparse.SUPPRESS,
    )

    parser.add_argument("--quiet", action="store_true", help="Suppress progress messages")

    args = parser.parse_args()

    matrix_path = Path(args.matrix_path).resolve()
    output_path = Path(args.output_path).resolve()
    verbose = not args.quiet

    if not matrix_path.exists():
        print(f"Error: Matrix file not found: {matrix_path}", file=sys.stderr)
        raise SystemExit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    technique = args.technique if args.technique is not None else TECHNIQUE

    # Resolve shared flags with technique-appropriate defaults
    lookahead_hybrid = args.lookahead if args.lookahead is not None else 64
    lookahead_halo = args.lookahead if args.lookahead is not None else 16
    hub_frac_hybrid = args.hub_frac if args.hub_frac is not None else 0.05
    hub_frac_halo = args.hub_frac if args.hub_frac is not None else 0.005
    m_open = args.bottomk_m_open if args.bottomk_m_open is not None else args.m_open

    try:
        if verbose:
            print(f"Loading matrix: {matrix_path}")
        t0 = time.perf_counter()
        _M = scipy.io.mmread(str(matrix_path))
        matrix = _M.tocsr() if hasattr(_M, "tocsr") else scipy.sparse.coo_matrix(_M).tocsr()
        load_ms = (time.perf_counter() - t0) * 1000
        print(f"<Timer>[loading] {load_ms:.6f} ms")

        if verbose:
            print(f"Running CLUB reordering (technique={technique})...")
        t0 = time.perf_counter()
        if technique == "classic":
            perm = reorder2(str(matrix_path), args.w, args.max_iters)
        elif technique == "multilevel":
            perm = multilevel_mask(str(matrix_path), [32, 16, 4, 1])
        elif technique == "hybrid":
            perm = hybrid(
                str(matrix_path),
                args.w,
                args.w_block,
                lookahead_hybrid,
                hub_frac_hybrid,
            )
        elif technique == "halo":
            out = halo(
                str(matrix_path),
                b=args.b,
                K=args.k,
                W=lookahead_halo,
                lambda_guard=args.lambda_guard,
                hub_frac=hub_frac_halo,
                sketch_type=args.sketch_type,
                pack_mode=args.pack_mode,
                M_open=m_open,
                open_theta=args.open_theta,
                score_by_jaccard=args.score_by_jaccard,
                precompress_tiles=args.precompress_tiles,
                partition_mode=False,
                part_levels=args.part_levels,
                fm_passes=args.fm_passes,
                part_eps=args.part_eps,
                max_bal_penalty=args.max_bal_penalty,
                strict_nnz_balance=args.strict_nnz_balance,
                symmetric=args.symmetric,
                seed=args.seed,
            )
            _save_and_report_halo("halo", out, matrix.shape, output_path, t0, verbose)
            return
        elif technique == "halo-part":
            out = halo_partition(
                str(matrix_path),
                b=args.b,
                K=args.k,
                W=lookahead_halo,
                lambda_guard=args.lambda_guard,
                hub_frac=hub_frac_halo,
                part_levels=args.part_levels,
                fm_passes=args.fm_passes,
                part_eps=args.part_eps,
                max_bal_penalty=args.max_bal_penalty,
                strict_nnz_balance=args.strict_nnz_balance,
                sketch_type=args.sketch_type,
                symmetric=args.symmetric,
                seed=args.seed,
            )
            _save_and_report_halo(
                "halo-part", out, matrix.shape, output_path, t0, verbose
            )
            return
        else:
            raise ValueError(f"Unknown technique: {technique!r}")

        perm = np.asarray(perm)
        reorder_ms = (time.perf_counter() - t0) * 1000
        print(f"<Timer>[reordering] {reorder_ms:.6f} ms")

        if len(perm) != matrix.shape[0]:
            raise RuntimeError(
                f"Permutation length ({len(perm)}) does not match matrix rows ({matrix.shape[0]})"
            )

        save_permutation(output_path, perm)

        if verbose:
            print(f"Permutation saved to {output_path}")

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
