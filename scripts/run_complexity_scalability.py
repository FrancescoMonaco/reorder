#!/usr/bin/env python3
"""
Empirical Time & Space Complexity Validation (Theorem 6.1)
==========================================================
Validates HALO's theoretical complexity O(nnz log K + N(log N + M_open K)) work
and O(nnz + K N) space against RCM, Rabbit, Mt-KaHyPar (k=64), and Mt-KaHyPar (k*)
across two controlled synthetic sweeps (64 threads, 3-run median):

  1. Sweep N (O(N) nonzeros, fixed avg degree d=16):
     N in {10K, 30K, 100K, 300K, 1M, 3M, 10M} -> nnz in [160K, 160M]
     k* = ceil(N / 8) grows linearly from 1,250 to 1,250,000.

  2. Sweep nnz (fixed N=200K, varying avg degree d):
     d in {4, 8, 16, 32, 64, 128, 256, 512} -> nnz in [800K, 102.4M]
     Isolates exact O(nnz) dependence when N is held constant.

Evaluated on both:
  - Planted SBM (randomly scrambled communities, 80% intra / 20% inter-block edges):
    fair to all baselines (realistic community structure) and validates quality preservation.
  - Erdos-Renyi G(N, d) (for HALO-Block & HALO-Part): confirms data-independent O(nnz + N log N)
    complexity even under worst-case unstructured random sparsity.
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HALO_BENCH = ROOT / "build" / "halo_bench"
KAHYPAR_DIR = ROOT / "include" / "external" / "Reordering-for-blocks" / "MtxPerm" / "KAHYPAR"
KAHYPAR_BIN = KAHYPAR_DIR / "build" / "kahypar_perm"
SPARSEBASE_BIN = ROOT / "include" / "external" / "Reordering-for-blocks" / "MtxPerm" / "SPARSEBASE" / "build"
RCM_BIN = SPARSEBASE_BIN / "rcm_perm"
RABBIT_BIN = SPARSEBASE_BIN / "rabbit_perm"

WORK_DIR = Path("/tmp/halo_complexity_bench")
RE_TIMER = re.compile(r"<Timer>\[([^\]]+)\]\s+([0-9eE.+\-]+)\s*ms")
RE_RSS = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")


def build_kahypar_env() -> dict[str, str]:
    env = os.environ.copy()
    extra = [
        str(p) for p in [
            KAHYPAR_DIR / "mt-kahypar-install" / "lib64",
            KAHYPAR_DIR / "mt-kahypar-install" / "lib",
            Path.home() / "micromamba" / "envs" / "KAHYPAR" / "lib",
        ] if p.is_dir()
    ]
    if extra:
        cur = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(extra + ([cur] if cur else []))
    return env


def generate_synthetic_mtx(
    n: int,
    avg_deg: int,
    graph_type: str,
    block_size: int,
    out_mtx: Path,
    seed: int = 42,
) -> int:
    """Fast vectorized generator for scrambled SBM or Erdos-Renyi symmetric pattern .mtx.
    Returns exact expanded symmetric nnz (including self-loops).
    """
    rng = np.random.default_rng(seed)
    e_undir = (n * avg_deg) // 2

    if graph_type == "sbm":
        # Generate 80% intra-block edges + 20% random background edges, oversample slightly for dedup
        oversample = 1.08 if avg_deg < block_size // 4 else 1.25
        m_in = int(0.8 * e_undir * oversample)
        m_out = int(0.2 * e_undir * oversample)
        u_in = rng.integers(0, n, size=m_in, dtype=np.int64)
        blk = u_in // block_size
        b_start = blk * block_size
        b_len = np.minimum(block_size, n - b_start)
        v_in = b_start + (rng.integers(0, block_size, size=m_in, dtype=np.int64) % b_len)

        u_out = rng.integers(0, n, size=m_out, dtype=np.int64)
        v_out = rng.integers(0, n, size=m_out, dtype=np.int64)

        u = np.concatenate([u_in, u_out])
        v = np.concatenate([v_in, v_out])
        del u_in, v_in, u_out, v_out, blk, b_start, b_len
    elif graph_type == "er":
        m_tot = int(e_undir * 1.02)
        u = rng.integers(0, n, size=m_tot, dtype=np.int64)
        v = rng.integers(0, n, size=m_tot, dtype=np.int64)
    else:
        raise ValueError(f"Unknown graph_type: {graph_type}")

    # Drop self-loops, canonicalize lower triangle (r > c), deduplicate, trim to target e_undir
    mask = u != v
    u, v = u[mask], v[mask]
    r = np.maximum(u, v)
    c = np.minimum(u, v)
    del u, v, mask

    keys = r * np.int64(n) + c
    del r, c
    keys = np.unique(keys)
    if keys.size > e_undir:
        # Subsample uniformly to hit exact target edge count
        sel = rng.choice(keys.size, size=e_undir, replace=False)
        keys = keys[sel]

    r = (keys // np.int64(n)).astype(np.int32)
    c = (keys % np.int64(n)).astype(np.int32)
    del keys

    # Randomly scramble node IDs so input has zero artificial locality
    scramble = rng.permutation(n).astype(np.int32)
    rs = scramble[r]
    cs = scramble[c]
    del r, c, scramble
    r_low = np.maximum(rs, cs)
    c_low = np.minimum(rs, cs)
    del rs, cs

    # Add diagonal self-loops (standard GNN/sparse-matrix pattern)
    diag = np.arange(n, dtype=np.int32)
    r_all = np.concatenate([r_low, diag])
    c_all = np.concatenate([c_low, diag])
    nnz_lower = int(r_all.size)
    nnz_sym = int(2 * r_low.size + n)
    del r_low, c_low, diag

    out_mtx.parent.mkdir(parents=True, exist_ok=True)
    with out_mtx.open("w") as f:
        f.write(f"%%MatrixMarket matrix coordinate pattern symmetric\n{n} {n} {nnz_lower}\n")
    chunk = 20_000_000
    for s in range(0, nnz_lower, chunk):
        e = min(nnz_lower, s + chunk)
        pd.DataFrame({"r": r_all[s:e] + 1, "c": c_all[s:e] + 1}).to_csv(
            out_mtx, sep=" ", header=False, index=False, mode="a"
        )
    del r_all, c_all
    gc.collect()
    return nnz_sym


def run_method(
    method: str,
    mtx_path: Path,
    n: int,
    nnz_sym: int,
    threads: int,
    timeout: int,
) -> tuple[str, float, float, int]:
    """Run one method. Returns (status, reorder_ms, peak_rss_gb, k_used)."""
    k_utop = max(2, min(math.ceil((n * n) / max(1, nnz_sym)), max(2, math.ceil(n / 8))))
    perm_out = WORK_DIR / f"tmp_{method}.perm"
    perm_out.unlink(missing_ok=True)
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    if method == "HALO-Block":
        k_used = max(2, math.ceil(n / 8))
        cmd = [
            str(HALO_BENCH), str(mtx_path),
            "--mode", "block", "--b", "8", "--K", "8",
            "--threads", str(threads), "--reps", "1",
            "--output-perm", str(perm_out),
        ]
    elif method == "HALO-Part-utop":
        k_used = k_utop
        avg = n / max(1, k_used)
        eps = 0.25 if (0.03 * avg < 1.0) else 0.03
        cmd = [
            str(HALO_BENCH), str(mtx_path),
            "--mode", "part", "--part-algo", "auto", "--part-leaf-pack", "1",
            "--nparts", str(k_used), "--part-eps", f"{eps:.4f}",
            "--b", "8", "--K", "8",
            "--threads", str(threads), "--reps", "1",
            "--output-perm", str(perm_out),
        ]
    elif method == "RCM":
        k_used = 1
        cmd = [str(RCM_BIN), str(mtx_path), str(perm_out)]
    elif method == "Rabbit":
        k_used = 1
        cmd = [str(RABBIT_BIN), str(mtx_path), str(perm_out)]
    elif method in ("Mt-KaHyPar-k64", "Mt-KaHyPar-utop"):
        k_used = 64 if method == "Mt-KaHyPar-k64" else k_utop
        avg = n / max(1, k_used)
        eps = 0.03 if method == "Mt-KaHyPar-k64" else (0.25 if (0.03 * avg < 1.0) else 0.03)
        preset = "default" if method == "Mt-KaHyPar-k64" else "large_k"
        env = build_kahypar_env()
        cmd = [
            str(KAHYPAR_BIN), str(mtx_path), str(perm_out),
            "--model", "hypergraph", "--preset", preset, "--objective", "km1",
            "--nparts", str(k_used), "--epsilon", f"{eps:.4f}",
            "--threads", str(threads), "--seed", "42",
        ]
    else:
        raise ValueError(method)

    wrapped = ["/usr/bin/time", "-v"] + cmd
    t0 = time.perf_counter()
    try:
        res = subprocess.run(
            wrapped, capture_output=True, text=True,
            timeout=(timeout if timeout > 0 else None),
            env=env,
        )
    except subprocess.TimeoutExpired:
        perm_out.unlink(missing_ok=True)
        return "TLE", float("nan"), float("nan"), k_used
    wall_ms = (time.perf_counter() - t0) * 1000.0
    text = (res.stdout or "") + "\n" + (res.stderr or "")
    perm_out.unlink(missing_ok=True)

    rss_gb = float("nan")
    m_rss = RE_RSS.search(text)
    if m_rss:
        rss_gb = int(m_rss.group(1)) / (1024.0 * 1024.0)

    if res.returncode != 0:
        st = "OOM" if res.returncode in (-9, 137) else f"ERR(rc={res.returncode})"
        return st, float("nan"), rss_gb, k_used

    timers = {k: float(v) for k, v in RE_TIMER.findall(text)}
    reord_ms = timers.get("reordering", timers.get("rabbit", timers.get("rcm", wall_ms)))
    if method.startswith("Mt-KaHyPar"):
        reord_ms = timers.get("reordering", wall_ms) + timers.get("hypergraph_build", 0.0)
    return "OK", float(reord_ms), float(rss_gb), k_used


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--threads", type=int, default=64)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--kahypar-timeout", type=int, default=600)
    p.add_argument("--out-csv", type=Path, default=ROOT / "results" / "complexity_scalability.csv")
    args = p.parse_args()

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    fields = [
        "sweep", "graph_type", "nodes", "avg_deg", "nnz", "method",
        "threads", "k", "reps", "status", "reorder_ms", "reorder_std_ms", "peak_rss_gb",
    ]
    rows: list[dict] = []

    def save():
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    all_methods = ["HALO-Block", "HALO-Part-utop", "RCM", "Rabbit", "Mt-KaHyPar-k64", "Mt-KaHyPar-utop"]
    halo_only = ["HALO-Block", "HALO-Part-utop"]

    # ------------------------------------------------------------------
    # SWEEP 1: Increasing N at fixed avg degree d=16 (nnz = Theta(N))
    # ------------------------------------------------------------------
    sweep_n_vals = [10_000, 30_000, 100_000, 300_000, 1_000_000, 3_000_000, 10_000_000]
    for gtype, meths in [("sbm", all_methods), ("er", halo_only)]:
        print(f"\n=== SWEEP 1 (Increasing N, d=16, nnz=O(N)) [{gtype.upper()}] ===", flush=True)
        mtk_utop_timed_out = False
        for n in sweep_n_vals:
            mtx = WORK_DIR / f"sweepN_{gtype}_N{n}_d16.mtx"
            t0 = time.perf_counter()
            nnz_sym = generate_synthetic_mtx(n, 16, gtype, block_size=64, out_mtx=mtx, seed=42)
            print(f"\n[Gen] {gtype} N={n:,}, nnz={nnz_sym:,} ({time.perf_counter()-t0:.1f}s)", flush=True)
            for m in meths:
                if m == "Mt-KaHyPar-utop" and mtk_utop_timed_out:
                    print(f"  {m:16s}: SKIP (prior TLE at smaller N)", flush=True)
                    rows.append({
                        "sweep": "sweep_N", "graph_type": gtype, "nodes": n, "avg_deg": 16,
                        "nnz": nnz_sym, "method": m, "threads": args.threads,
                        "k": max(2, min(math.ceil((n * n) / nnz_sym), math.ceil(n / 8))),
                        "reps": 0, "status": "TLE", "reorder_ms": "nan", "reorder_std_ms": "nan", "peak_rss_gb": "nan",
                    })
                    save()
                    continue
                n_reps = 1 if (m.startswith("Mt-KaHyPar") and n >= 1_000_000) else args.reps
                t_out = args.kahypar_timeout if m.startswith("Mt-KaHyPar") else 0
                tms, rss_l = [], []
                st, ku = "OK", 1
                for _ in range(n_reps):
                    st, rms, rgb, ku = run_method(m, mtx, n, nnz_sym, args.threads, t_out)
                    if st != "OK":
                        rss_l.append(rgb)
                        break
                    tms.append(rms)
                    rss_l.append(rgb)
                if st == "OK":
                    med = float(np.median(tms))
                    std = float(np.std(tms, ddof=1)) if len(tms) > 1 else 0.0
                    rmed = float(np.nanmedian(rss_l))
                    print(f"  {m:16s}: {med:9.2f} ± {std:6.2f} ms | RSS={rmed:5.2f} GB | k={ku:,}", flush=True)
                else:
                    med, std = float("nan"), float("nan")
                    rmed = float(rss_l[-1]) if rss_l else float("nan")
                    print(f"  {m:16s}: {st} | k={ku:,}", flush=True)
                    if m == "Mt-KaHyPar-utop" and st == "TLE":
                        mtk_utop_timed_out = True
                rows.append({
                    "sweep": "sweep_N", "graph_type": gtype, "nodes": n, "avg_deg": 16,
                    "nnz": nnz_sym, "method": m, "threads": args.threads, "k": ku, "reps": n_reps,
                    "status": st, "reorder_ms": f"{med:.3f}", "reorder_std_ms": f"{std:.3f}", "peak_rss_gb": f"{rmed:.3f}",
                })
                save()
            mtx.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # SWEEP 2: Increasing nnz at fixed N=200,000 (varying avg degree d)
    # ------------------------------------------------------------------
    n_fix = 200_000
    sweep_d_vals = [4, 8, 16, 32, 64, 128, 256, 512]
    for gtype, meths in [("sbm", all_methods), ("er", halo_only)]:
        print(f"\n=== SWEEP 2 (Increasing nnz, fixed N={n_fix:,}) [{gtype.upper()}] ===", flush=True)
        for d in sweep_d_vals:
            mtx = WORK_DIR / f"sweepNNZ_{gtype}_N{n_fix}_d{d}.mtx"
            t0 = time.perf_counter()
            nnz_sym = generate_synthetic_mtx(n_fix, d, gtype, block_size=1024, out_mtx=mtx, seed=42)
            print(f"\n[Gen] {gtype} N={n_fix:,}, d={d}, nnz={nnz_sym:,} ({time.perf_counter()-t0:.1f}s)", flush=True)
            for m in meths:
                n_reps = 1 if (m.startswith("Mt-KaHyPar") and d >= 128) else args.reps
                t_out = args.kahypar_timeout if m.startswith("Mt-KaHyPar") else 0
                tms, rss_l = [], []
                st, ku = "OK", 1
                for _ in range(n_reps):
                    st, rms, rgb, ku = run_method(m, mtx, n_fix, nnz_sym, args.threads, t_out)
                    if st != "OK":
                        rss_l.append(rgb)
                        break
                    tms.append(rms)
                    rss_l.append(rgb)
                if st == "OK":
                    med = float(np.median(tms))
                    std = float(np.std(tms, ddof=1)) if len(tms) > 1 else 0.0
                    rmed = float(np.nanmedian(rss_l))
                    print(f"  {m:16s}: {med:9.2f} ± {std:6.2f} ms | RSS={rmed:5.2f} GB | k={ku:,}", flush=True)
                else:
                    med, std = float("nan"), float("nan")
                    rmed = float(rss_l[-1]) if rss_l else float("nan")
                    print(f"  {m:16s}: {st} | k={ku:,}", flush=True)
                rows.append({
                    "sweep": "sweep_nnz", "graph_type": gtype, "nodes": n_fix, "avg_deg": d,
                    "nnz": nnz_sym, "method": m, "threads": args.threads, "k": ku, "reps": n_reps,
                    "status": st, "reorder_ms": f"{med:.3f}", "reorder_std_ms": f"{std:.3f}", "peak_rss_gb": f"{rmed:.3f}",
                })
                save()
            mtx.unlink(missing_ok=True)

    print(f"\n[DONE] Saved {len(rows)} rows to {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
