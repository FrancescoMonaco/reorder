#!/usr/bin/env python3
"""
Billion-Scale Extreme-k Partitioning & Hardware Matrix Blocking Benchmark
=========================================================================
Evaluates all 4 billion-edge graphs in /data/matrices/billion:
  1. GAP-twitter    ( 61.6M rows, 1.47B nnz, general,    32-bit CSR path)
  2. sk-2005        ( 50.6M rows, 1.95B nnz, general,    32-bit CSR path)
  3. com-Friendster ( 65.6M rows, 3.61B nnz, symmetric,  64-bit CSR path)
  4. GAP-kron       (134.2M rows, 4.22B nnz, symmetric,  64-bit CSR path)

Compares on deterministically scrambled inputs (seed=42, plus unmodified check for
external baselines which are given a generous 900s wall timeout to cover 30-44GB I/O):
  - Scrambled-Baseline (--eval-only --scramble --eval-k 64)
  - HALO-Block         (64T, b=8, K=8, k = ceil(N/8) = 6.3M..16.8M)
  - HALO-Part-k64      (64T, multilevel, k = 64)
  - HALO-Part-utop     (64T, multilevel, k = k*_utop = 1.19M..4.27M)
  - Mt-KaHyPar-k64     (64T, large_k, k = 64, 900s wall timeout)
  - Mt-KaHyPar-utop    (64T, large_k, k = k*_utop, 900s wall timeout)
  - PaToH-Speed-k64    (1T, speed, k = 64, 900s wall timeout)
  - Rabbit             (64T, 900s wall timeout)
  - RCM                (1T, 900s wall timeout)

Features:
  - Strict RSS tracking via /usr/bin/time -v (for external tools) and getrusage (HALO)
  - Full --resume support (skips already-recorded (matrix, method) rows)
  - Ephemeral /tmp perm cleanup (zero $HOME quota waste)
  - Transparent status logging: OK | TLE | OOM | ERR
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HALO_BENCH = ROOT / "build" / "halo_bench"
KAHYPAR_DIR = ROOT / "include" / "external" / "Reordering-for-blocks" / "MtxPerm" / "KAHYPAR"
KAHYPAR_BIN = KAHYPAR_DIR / "build" / "kahypar_perm"
SPARSEBASE_BIN = ROOT / "include" / "external" / "Reordering-for-blocks" / "MtxPerm" / "SPARSEBASE" / "build"
PATOH_BIN = SPARSEBASE_BIN / "patoh_perm"
RCM_BIN = SPARSEBASE_BIN / "rcm_perm"
RABBIT_BIN = SPARSEBASE_BIN / "rabbit_perm"

BILLION_MATRICES = [
    ("GAP-twitter",    Path("/data/matrices/billion/GAP-twitter/GAP-twitter.mtx"),       61578415,  1468364884, False),
    ("sk-2005",        Path("/data/matrices/billion/sk-2005/sk-2005.mtx"),               50636154,  1949412601, False),
    ("com-Friendster", Path("/data/matrices/billion/com-Friendster/com-Friendster.mtx"), 65608366,  3612134270, True),
    ("GAP-kron",       Path("/data/matrices/billion/GAP-kron/GAP-kron.mtx"),            134217726,  4223264644, True),
]

RE_TIMER = re.compile(r"<Timer>\[([^\]]+)\]\s+([0-9eE.+\-]+)\s*ms")
RE_METRIC = re.compile(r"<Metric>\[([^\]]+)\]\s+([0-9eE.+\-]+)")
RE_MAXRSS = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")

CSV_FIELDS = [
    "matrix", "rows", "nnz", "symmetric", "method", "k", "threads", "reps", "ptr_bits",
    "status", "load_s", "reorder_s", "reorder_std_s", "reorder_min_s", "reorder_max_s",
    "sketch_s", "wave_s", "pack_s", "wall_s",
    "peak_rss_gb", "ntiles_bxb", "delta_hw", "delta_max", "delta_bx1", "psi",
    "km1_cut", "edge_cut_ratio", "imbalance_rows", "imbalance_nnz", "notes",
]


def compute_k_utopian(n: int, nnz: int, b: int = 8) -> int:
    k_raw = math.ceil((n * n) / max(1, nnz))
    k_max = max(2, math.ceil(n / b))
    return max(2, min(k_raw, k_max))


def compute_epsilon(n: int, k: int) -> float:
    avg = n / max(1, k)
    if avg <= 16:
        return 0.20
    if avg <= 64:
        return 0.10
    return 0.05


def build_kahypar_env() -> dict[str, str]:
    env = os.environ.copy()
    extra = []
    for cand in [
        KAHYPAR_DIR / "mt-kahypar-install" / "lib64",
        KAHYPAR_DIR / "mt-kahypar-install" / "lib",
        Path.home() / "micromamba" / "envs" / "KAHYPAR" / "lib",
    ]:
        if cand.is_dir():
            extra.append(str(cand))
    if extra:
        cur = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(extra + ([cur] if cur else []))
    return env


def run_with_time(cmd: list[str], timeout: int, env: dict[str, str] | None = None) -> tuple[str, int, str, str, float, float]:
    """Run command wrapped in /usr/bin/time -v to capture exact peak RSS (GB) & wall time (s)."""
    wrapped = ["/usr/bin/time", "-v"] + cmd if Path("/usr/bin/time").is_file() else cmd
    t0 = time.perf_counter()
    try:
        res = subprocess.run(wrapped, capture_output=True, text=True, timeout=timeout, env=env)
        wall_s = time.perf_counter() - t0
        out, err = res.stdout or "", res.stderr or ""
        m_rss = RE_MAXRSS.search(err)
        rss_gb = (int(m_rss.group(1)) / (1024.0 * 1024.0)) if m_rss else float("nan")
        comb = (out + "\n" + err).lower()
        if res.returncode == 0:
            return "OK", 0, out, err, wall_s, rss_gb
        if res.returncode in (-9, 137) or "bad_alloc" in comb or "out of memory" in comb or "cannot allocate" in comb:
            return "OOM", res.returncode, out, err, wall_s, rss_gb
        return "ERR", res.returncode, out, err, wall_s, rss_gb
    except subprocess.TimeoutExpired as e:
        wall_s = time.perf_counter() - t0
        out = (e.stdout.decode(errors="ignore") if isinstance(e.stdout, bytes) else (e.stdout or ""))
        err = (e.stderr.decode(errors="ignore") if isinstance(e.stderr, bytes) else (e.stderr or ""))
        return "TLE", -1, out, err, wall_s, float("nan")


def extract_last_note(err: str, rc: int) -> str:
    # Filter out /usr/bin/time -v summary lines
    lines = [
        ln.strip() for ln in err.splitlines()
        if ln.strip() and not ln.strip().startswith((
            "Command being timed:", "User time", "System time", "Percent of CPU",
            "Elapsed (wall clock)", "Average shared", "Average unshared", "Average stack",
            "Average total", "Maximum resident", "Average resident", "Major (requiring",
            "Minor (reclaiming", "Voluntary context", "Involuntary context", "Swaps:",
            "File system", "Socket messages", "Signals delivered", "Page size", "Exit status",
            "Command exited with", "Command terminated by",
        ))
    ]
    return (lines[-1][:140] if lines else f"rc={rc}")


def parse_halo_output(text: str) -> tuple[dict[str, float], dict[str, float]]:
    timers = {k: float(v) for k, v in RE_TIMER.findall(text)}
    metrics = {k: float(v) for k, v in RE_METRIC.findall(text)}
    return timers, metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Billion-scale extreme-k partitioning & blocking benchmark")
    parser.add_argument("--matrices", nargs="+", default=[m[0] for m in BILLION_MATRICES])
    parser.add_argument("--methods", nargs="+", default=[
        "Scrambled-Baseline",
        "HALO-Block",
        "HALO-Part-k64",
        "HALO-Part-utop",
        "Rabbit",
        "RCM",
        "PaToH-Speed-k64",
        "Mt-KaHyPar-k64",
        "Mt-KaHyPar-utop",
    ])
    parser.add_argument("--threads", type=int, default=64)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=900, help="Wall timeout in seconds (covers 30-44GB I/O + 600s compute)")
    parser.add_argument("--out-csv", type=str, default=str(ROOT / "results" / "billion_scale_extreme_k.csv"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done_keys: set[tuple[str, str]] = set()
    if args.resume and out_csv.is_file():
        with out_csv.open() as f:
            for r in csv.DictReader(f):
                done_keys.add((r["matrix"], r["method"]))
        print(f"[Resume] Loaded {len(done_keys)} existing rows from {out_csv}", flush=True)
    else:
        with out_csv.open("w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

    work_dir = Path(tempfile.mkdtemp(prefix="billion_halo_", dir="/tmp"))
    try:
        for name, mtx_path, n_rows, est_nnz, is_sym in BILLION_MATRICES:
            if name not in args.matrices:
                continue
            k_ext = math.ceil(n_rows / 8)
            k_utop = compute_k_utopian(n_rows, est_nnz, b=8)
            print(f"\n========================================================================", flush=True)
            print(f"MATRIX: {name} (N={n_rows:,}, nnz~{est_nnz:,}, sym={is_sym}, k_ext={k_ext:,}, k*={k_utop:,})", flush=True)
            print(f"========================================================================", flush=True)

            for method in args.methods:
                if (name, method) in done_keys:
                    print(f"  [Skip] {name} / {method} already recorded.", flush=True)
                    continue

                print(f"  [Run] {name} :: {method} ...", flush=True)
                perm_tmp = work_dir / f"{name}_{method}.perm"
                env = os.environ.copy()
                env["OMP_NUM_THREADS"] = str(args.threads)

                row: dict[str, object] = {f: "" for f in CSV_FIELDS}
                row.update({
                    "matrix": name, "rows": n_rows, "nnz": est_nnz,
                    "symmetric": int(is_sym), "method": method,
                })

                if method == "Scrambled-Baseline":
                    cmd = [
                        str(HALO_BENCH), str(mtx_path),
                        "--eval-only", "--scramble", "--b", "8", "--eval-k", "64",
                        "--threads", str(args.threads),
                    ]
                    k_val, thr = 64, args.threads
                elif method == "HALO-Block":
                    cmd = [
                        str(HALO_BENCH), str(mtx_path),
                        "--mode", "block", "--b", "8", "--K", "8",
                        "--threads", str(args.threads), "--reps", str(args.reps), "--scramble",
                    ]
                    k_val, thr = k_ext, args.threads
                elif method == "HALO-Part-k64":
                    cmd = [
                        str(HALO_BENCH), str(mtx_path),
                        "--mode", "part", "--part-algo", "multilevel", "--part-leaf-pack", "1",
                        "--nparts", "64", "--part-eps", "0.05", "--eval-k", "64",
                        "--b", "8", "--K", "8", "--threads", str(args.threads), "--reps", str(args.reps), "--scramble",
                    ]
                    k_val, thr = 64, args.threads
                elif method == "HALO-Part-utop":
                    eps = compute_epsilon(n_rows, k_utop)
                    cmd = [
                        str(HALO_BENCH), str(mtx_path),
                        "--mode", "part", "--part-algo", "multilevel", "--part-leaf-pack", "1",
                        "--nparts", str(k_utop), "--part-eps", f"{eps:.4f}", "--eval-k", str(k_utop),
                        "--b", "8", "--K", "8", "--threads", str(args.threads), "--reps", str(args.reps), "--scramble",
                    ]
                    k_val, thr = k_utop, args.threads
                elif method == "HALO-Part-1P-utop":
                    eps = compute_epsilon(n_rows, k_utop)
                    cmd = [
                        str(HALO_BENCH), str(mtx_path),
                        "--mode", "part", "--part-algo", "auto", "--part-leaf-pack", "1",
                        "--nparts", str(k_utop), "--part-eps", f"{eps:.4f}", "--eval-k", str(k_utop),
                        "--b", "8", "--K", "8", "--threads", str(args.threads), "--reps", str(args.reps), "--scramble",
                    ]
                    k_val, thr = k_utop, args.threads
                elif method == "Rabbit":
                    cmd = [str(RABBIT_BIN), str(mtx_path), str(perm_tmp)]
                    k_val, thr = 1, args.threads
                elif method == "RCM":
                    cmd = [str(RCM_BIN), str(mtx_path), str(perm_tmp)]
                    k_val, thr = 1, 1
                elif method == "PaToH-Speed-k64":
                    cmd = [
                        str(PATOH_BIN), str(mtx_path), str(perm_tmp),
                        "--nparts", "64", "--objective", "connectivity",
                        "--preset", "speed", "--epsilon", "0.05", "--seed", "42",
                    ]
                    k_val, thr = 64, 1
                elif method == "Mt-KaHyPar-k64":
                    env = build_kahypar_env()
                    cmd = [
                        str(KAHYPAR_BIN), str(mtx_path), str(perm_tmp),
                        "--model", "hypergraph", "--preset", "large_k", "--objective", "km1",
                        "--nparts", "64", "--epsilon", "0.05",
                        "--threads", str(args.threads), "--seed", "42",
                    ]
                    k_val, thr = 64, args.threads
                elif method == "Mt-KaHyPar-utop":
                    eps = compute_epsilon(n_rows, k_utop)
                    env = build_kahypar_env()
                    cmd = [
                        str(KAHYPAR_BIN), str(mtx_path), str(perm_tmp),
                        "--model", "hypergraph", "--preset", "large_k", "--objective", "km1",
                        "--nparts", str(k_utop), "--epsilon", f"{eps:.4f}",
                        "--threads", str(args.threads), "--seed", "42",
                    ]
                    k_val, thr = k_utop, args.threads
                else:
                    raise ValueError(f"Unknown method: {method}")

                row["k"] = k_val
                row["threads"] = thr
                row["reps"] = args.reps
                status, rc, out, err, wall_s, rss_gb = run_with_time(cmd, timeout=args.timeout, env=env)
                timers, metrics = parse_halo_output(out + "\n" + err)

                row["status"] = status
                row["wall_s"] = round(wall_s, 2)
                if "peak_rss_mb" in metrics:
                    row["peak_rss_gb"] = round(metrics["peak_rss_mb"] / 1024.0, 2)
                elif not math.isnan(rss_gb):
                    row["peak_rss_gb"] = round(rss_gb, 2)

                if status == "OK":
                    if "loading" in timers:
                        row["load_s"] = round(timers["loading"] / 1000.0, 2)
                    reord_ms = timers.get("reordering", timers.get("rabbit", timers.get("rcm", float("nan"))))
                    if method.startswith("Mt-KaHyPar") and "hypergraph_build" in timers and not math.isnan(reord_ms):
                        reord_ms += timers["hypergraph_build"]
                    if not math.isnan(reord_ms):
                        row["reorder_s"] = round(reord_ms / 1000.0, 2)
                    if "reordering_std_ms" in metrics:
                        row["reorder_std_s"] = round(metrics["reordering_std_ms"] / 1000.0, 2)
                    if "reordering_min_ms" in metrics:
                        row["reorder_min_s"] = round(metrics["reordering_min_ms"] / 1000.0, 2)
                    if "reordering_max_ms" in metrics:
                        row["reorder_max_s"] = round(metrics["reordering_max_ms"] / 1000.0, 2)
                    if "sketch" in timers:
                        row["sketch_s"] = round(timers["sketch"] / 1000.0, 2)
                    if "wave" in timers:
                        row["wave_s"] = round(timers["wave"] / 1000.0, 2)
                    if "pack" in timers:
                        row["pack_s"] = round(timers["pack"] / 1000.0, 2)

                    # If external tool succeeded and wrote a perm file, evaluate it cleanly with halo_bench --eval-perm!
                    if method not in ("Scrambled-Baseline", "HALO-Block", "HALO-Part-k64", "HALO-Part-utop", "HALO-Part-1P-utop") and perm_tmp.is_file():
                        eval_cmd = [
                            str(HALO_BENCH), str(mtx_path),
                            "--eval-perm", str(perm_tmp), "--b", "8",
                            "--eval-k", str(k_val if k_val >= 2 else 64),
                            "--threads", str(args.threads),
                        ]
                        est_s, _, eout, eerr, _, _ = run_with_time(eval_cmd, timeout=600)
                        if est_s == "OK":
                            _, em = parse_halo_output(eout + "\n" + eerr)
                            metrics.update(em)
                        else:
                            row["notes"] = f"eval_{est_s}: {extract_last_note(eerr, -1)}"

                    if "rows" in metrics:
                        row["rows"] = int(metrics["rows"])
                    if "nnz" in metrics:
                        row["nnz"] = int(metrics["nnz"])
                    if "ptr_bits" in metrics:
                        row["ptr_bits"] = int(metrics["ptr_bits"])
                    for mk in ("ntiles_bxb", "km1_cut"):
                        if mk in metrics:
                            row[mk] = int(metrics[mk])
                    for mk in ("delta_hw", "delta_max", "delta_bx1", "psi", "edge_cut_ratio", "imbalance_rows", "imbalance_nnz"):
                        if mk in metrics:
                            row[mk] = round(metrics[mk], 6)
                else:
                    row["notes"] = extract_last_note(err, rc)

                perm_tmp.unlink(missing_ok=True)
                with out_csv.open("a", newline="") as f:
                    csv.DictWriter(f, fieldnames=CSV_FIELDS).writerow(row)
                done_keys.add((name, method))

                std_str = f"±{row['reorder_std_s']}s" if row["reorder_std_s"] != "" else ""
                print(
                    f"    -> {method:18s} | {status:3s} | reord={row['reorder_s'] or '--':>7}s{std_str:>7} | wall={row['wall_s']:>6}s | "
                    f"RSS={row['peak_rss_gb'] or '--':>6}GB | d8={row['delta_hw'] or '--':>8} | "
                    f"d8x1={row['delta_bx1'] or '--':>8} | cut={row['edge_cut_ratio'] or '--':>8} | {row['notes']}",
                    flush=True,
                )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    print(f"\nDone! Results saved to {out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
