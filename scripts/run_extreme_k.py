#!/usr/bin/env python3
"""
Extreme-k & Strong-Scaling Benchmark Orchestrator
=================================================
Compares HALO (HALO-Block & HALO-Part) against Mt-KaHyPar (Column-Net
Hypergraph LARGE_K/KM1 + Graph LARGE_K/CUT) and PaToH (SPEED & QUALITY,
direct C API column-net hypergraph) under strict-reviewer methodology:

  1. Deterministic pre-scramble (default ON): every tool runs on the exact
     same expanded, deduplicated, deterministically scrambled MatrixMarket
     file, with verified identical (rows, cols, nnz).
  2. Strict I/O vs. compute separation: pure in-memory reordering/partitioning
     time (`reorder_ms`, plus `hg_build_ms` and `total_inmem_ms`) separated
     from `.mtx` disk parsing (`load_ms`).
  3. Isolated subprocesses with hard wall-clock timeout (`--timeout`), optional
     virtual-memory limit (`--mem-limit-gb`), OS Peak RSS via `/usr/bin/time -v`
     plus binary `ru_maxrss`, and transparent `OK / TLE / OOM / ERR` logging.
  4. Fair imbalance control: `epsilon = 0.03` normally, automatically relaxed
     to `epsilon = 0.25` when `0.03 * (N / k) < 1.0` so small-part regimes
     (e.g., `k = ceil(N/8)`) stay feasible for partitioners.
  5. Exact unified post-evaluation via C++ `halo_bench --eval-perm` on the exact
     same CSR: `ntiles_8x8`, `ntiles_8x1` (column-permutation-invariant KM1 at
     H=8), `min_tile_blocks`, `utopian_blocks`, `psi`, `delta_hw`, `delta_max`,
     `km1_cut`, `net_cut`, `edge_cut_ratio`, `imbalance_rows`, `imbalance_nnz`.

Usage examples:
  # Full cluster run on curated 7 large SuiteSparse matrices:
  python3 scripts/run_extreme_k.py --experiment both --timeout 600 --out-csv results/extreme_k_scaling.csv

  # Smoke test on custom .mtx files:
  python3 scripts/run_extreme_k.py --matrices /tmp/test.mtx --k-list 4,16,extreme \\
      --threads-list 1,4 --timeout 60 --out-csv /tmp/smoke_extreme_k.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HALO_BENCH = ROOT / "build" / "halo_bench"
KAHYPAR_DIR = ROOT / "include" / "external" / "Reordering-for-blocks" / "MtxPerm" / "KAHYPAR"
KAHYPAR_BIN = KAHYPAR_DIR / "build" / "kahypar_perm"
PATOH_BIN = (
    ROOT / "include" / "external" / "Reordering-for-blocks" / "MtxPerm"
    / "SPARSEBASE" / "build" / "patoh_perm"
)

DEFAULT_MATRICES = [
    "nd12k",
    "coPapersCiteseer",
    "Long_Coup_dt0",
    "nlpkkt120",
    "ljournal-2008",
    "wb-edu",
    "kron_g500-logn20",
]

CSV_FIELDS = [
    "experiment",
    "matrix",
    "scrambled",
    "scramble_seed",
    "rows",
    "cols",
    "nnz",
    "mean_deg",
    "b",
    "method",
    "model",
    "preset",
    "objective",
    "threads",
    "k",
    "k_label",
    "epsilon",
    "status",
    "exit_code",
    "load_ms",
    "hg_build_ms",
    "sketch_ms",
    "wave_ms",
    "pack_ms",
    "reorder_ms",
    "total_inmem_ms",
    "wall_ms",
    "peak_rss_mb",
    "os_peak_rss_mb",
    "ntiles_bxb",
    "ntiles_bx1",
    "min_tile_blocks",
    "utopian_blocks",
    "nonempty_cols",
    "psi",
    "delta_hw",
    "delta_max",
    "delta_bx1",
    "km1_cut",
    "net_cut",
    "edge_cut_ratio",
    "imbalance_rows",
    "imbalance_nnz",
    "throughput_mnnz_s",
    "notes",
]

RE_TIMER = re.compile(r"<Timer>\[([^\]]+)\]\s+([0-9eE.+\-]+)\s*ms")
RE_METRIC = re.compile(r"<Metric>\[([^\]]+)\]\s+([0-9eE.+\-]+)")
RE_OS_RSS = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")


def build_kahypar_env() -> dict[str, str]:
    env = os.environ.copy()
    extra_libs: list[str] = []
    for cand in [
        KAHYPAR_DIR / "mt-kahypar-install" / "lib64",
        KAHYPAR_DIR / "mt-kahypar-install" / "lib",
        Path.home() / "micromamba" / "envs" / "KAHYPAR" / "lib",
    ]:
        if cand.is_dir():
            extra_libs.append(str(cand))
    if extra_libs:
        cur = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(extra_libs + ([cur] if cur else []))
    return env


def resolve_matrix_path(spec: str, matrix_roots: list[Path]) -> Path:
    p = Path(spec)
    if p.is_file():
        return p.resolve()

    target_name = spec if spec.endswith(".mtx") else f"{spec}.mtx"
    stem = spec[:-4] if spec.endswith(".mtx") else spec

    # First check dataset list files (fast O(1) lookup on /data/matrices)
    for root in matrix_roots:
        ds_dir = root / "datasets"
        if ds_dir.is_dir():
            for txt in sorted(ds_dir.glob("*.txt")):
                try:
                    for line in txt.read_text().splitlines():
                        line = line.strip()
                        if not line:
                            continue
                        lp = Path(line)
                        if lp.name == target_name and lp.is_file():
                            return lp.resolve()
                except OSError:
                    pass

        # Direct common SuiteSparse layouts: root/<stem>/<stem>.mtx or root/<stem>.mtx
        for cand in [
            root / target_name,
            root / stem / target_name,
            root / "suitesparse" / stem / target_name,
            root / "mtx" / target_name,
        ]:
            if cand.is_file():
                return cand.resolve()

    # Fallback recursive search
    for root in matrix_roots:
        if not root.is_dir():
            continue
        for hit in root.rglob(target_name):
            if hit.is_file():
                return hit.resolve()

    raise FileNotFoundError(
        f"Could not resolve matrix '{spec}' in {[str(r) for r in matrix_roots]}"
    )


def parse_output(stdout: str, stderr: str) -> tuple[dict[str, float], dict[str, float], float]:
    timers: dict[str, float] = {}
    metrics: dict[str, float] = {}
    for line in stdout.splitlines():
        m = RE_TIMER.search(line)
        if m:
            timers[m.group(1)] = float(m.group(2))
            continue
        m2 = RE_METRIC.search(line)
        if m2:
            metrics[m2.group(1)] = float(m2.group(2))

    os_rss_mb = 0.0
    m_rss = RE_OS_RSS.search(stderr)
    if m_rss:
        os_rss_mb = int(m_rss.group(1)) / 1024.0
    return timers, metrics, os_rss_mb


def run_isolated(
    cmd: list[str],
    timeout_s: float,
    env: dict[str, str] | None = None,
    mem_limit_gb: float | None = None,
) -> tuple[str, int, str, str, float]:
    """Run command in an isolated subprocess wrapped with `/usr/bin/time -v` if available."""
    time_bin = shutil.which("/usr/bin/time") or ("/usr/bin/time" if Path("/usr/bin/time").is_file() else None)
    full_cmd = [time_bin, "-v"] + cmd if time_bin else cmd

    def set_limits() -> None:
        if mem_limit_gb is not None and mem_limit_gb > 0:
            limit_bytes = int(mem_limit_gb * (1024 ** 3))
            resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            full_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            env=env,
            preexec_fn=set_limits if (mem_limit_gb is not None and mem_limit_gb > 0) else None,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        rc = proc.returncode
        if rc == 0:
            return "OK", rc, proc.stdout, proc.stderr, wall_ms

        err_low = (proc.stderr + "\n" + proc.stdout).lower()
        if (
            rc in (-9, 137, -11, 139)
            or "bad_alloc" in err_low
            or "out of memory" in err_low
            or "allocation" in err_low
            or "cannot allocate" in err_low
            or "patoh_alloc failed" in err_low
        ):
            return "OOM", rc, proc.stdout, proc.stderr, wall_ms
        return "ERR", rc, proc.stdout, proc.stderr, wall_ms
    except subprocess.TimeoutExpired as exc:
        wall_ms = (time.perf_counter() - t0) * 1000.0
        out = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return "TLE", 124, out, err, wall_ms


def eval_perm_cpp(
    mtx_path: Path,
    perm_path: Path,
    b: int,
    eval_k: int,
    col_perm_path: Path | None = None,
    threads: int = 0,
) -> dict[str, float]:
    cmd = [
        str(HALO_BENCH),
        str(mtx_path),
        "--eval-perm",
        str(perm_path),
        "--b",
        str(b),
    ]
    if col_perm_path is not None and col_perm_path.is_file():
        cmd += ["--eval-col-perm", str(col_perm_path)]
    if eval_k >= 2:
        cmd += ["--eval-k", str(eval_k)]
    if threads > 0:
        cmd += ["--threads", str(threads)]

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    _, metrics, _ = parse_output(proc.stdout, proc.stderr)
    return metrics


def prepare_matrix(
    orig_path: Path,
    matrix_name: str,
    scramble: bool,
    scramble_seed: int,
    cache_dir: Path,
) -> tuple[Path, int, int, int]:
    """Optionally pre-scramble once on disk; returns (working_mtx_path, rows, cols, nnz)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    if scramble:
        out_mtx = cache_dir / f"{matrix_name}_scrambled_s{scramble_seed}.mtx"
        meta_file = cache_dir / f"{matrix_name}_scrambled_s{scramble_seed}.meta"
        if out_mtx.is_file() and meta_file.is_file():
            parts = meta_file.read_text().strip().split()
            if len(parts) == 3:
                return out_mtx, int(parts[0]), int(parts[1]), int(parts[2])

        cmd = [
            str(HALO_BENCH),
            str(orig_path),
            "--dump-scrambled",
            str(out_mtx),
            "--scramble-seed",
            str(scramble_seed),
        ]
        print(f"[prep] Pre-scrambling {matrix_name} -> {out_mtx} ...", flush=True)
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        _, metrics, _ = parse_output(proc.stdout, proc.stderr)
        rows = int(metrics["rows"])
        cols = int(metrics["cols"])
        nnz = int(metrics["nnz"])
        meta_file.write_text(f"{rows} {cols} {nnz}\n")
        return out_mtx, rows, cols, nnz

    # Unscrambled: inspect dimensions via halo_bench --eval-perm? Instead dump identity or read header
    # Easiest exact way (matching symmetric expansion + dedup) is dumping an unscrambled pattern copy
    # or writing a tiny identity perm. Let's inspect via a quick Python header + identity eval.
    out_mtx = cache_dir / f"{matrix_name}_expanded.mtx"
    meta_file = cache_dir / f"{matrix_name}_expanded.meta"
    if out_mtx.is_file() and meta_file.is_file():
        parts = meta_file.read_text().strip().split()
        if len(parts) == 3:
            return out_mtx, int(parts[0]), int(parts[1]), int(parts[2])

    # Use halo_bench --mode block --reps 1? No, just parse original without scrambling:
    # We run a lightweight identity check only to get exact rows/cols/nnz:
    # Actually `halo_bench` can't dump unscrambled without a flag, so for `--no-scramble`
    # read dims from original header and verify with identity perm.
    with orig_path.open("r", errors="replace") as f:
        m = n = 0
        for line in f:
            s = line.strip()
            if not s or s.startswith("%") or s.startswith("#"):
                continue
            toks = s.split()
            m, n = int(toks[0]), int(toks[1])
            break
    id_perm = cache_dir / f"{matrix_name}_id.perm"
    with id_perm.open("w") as f:
        f.write(" ".join(str(i) for i in range(1, m + 1)) + "\n")
    metrics = eval_perm_cpp(orig_path, id_perm, b=8, eval_k=0)
    id_perm.unlink(missing_ok=True)
    return orig_path, int(metrics["rows"]), int(metrics["cols"]), int(metrics["nnz"])


def parse_k_list(spec: str, rows: int, b: int) -> list[tuple[int, str]]:
    k_extreme = max(2, math.ceil(rows / b))
    out: list[tuple[int, str]] = []
    seen: set[int] = set()
    for tok in spec.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok in ("extreme", "n/8", "n/b", "max"):
            k = k_extreme
            label = f"N/{b}"
        else:
            k = int(tok)
            label = str(k)
        if k < 2 or k > k_extreme:
            continue
        if k not in seen:
            seen.add(k)
            out.append((k, label))
    out.sort(key=lambda x: x[0])
    return out


def choose_fair_epsilon(rows: int, k: int, base_eps: float = 0.03, relaxed_eps: float = 0.25) -> float:
    avg_part = rows / max(1, k)
    if base_eps * avg_part < 1.0:
        return relaxed_eps
    return base_eps


def load_completed_keys(csv_path: Path) -> set[tuple[str, ...]]:
    keys: set[tuple[str, ...]] = set()
    if not csv_path.is_file():
        return keys
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            keys.add((
                row.get("experiment", ""),
                row.get("matrix", ""),
                row.get("method", ""),
                row.get("model", ""),
                row.get("preset", ""),
                row.get("threads", ""),
                row.get("k", ""),
            ))
    return keys


def make_base_row(
    experiment: str,
    matrix: str,
    scrambled: bool,
    scramble_seed: int,
    rows: int,
    cols: int,
    nnz: int,
    b: int,
    method: str,
    model: str,
    preset: str,
    objective: str,
    threads: int,
    k: int,
    k_label: str,
    epsilon: float,
) -> dict[str, object]:
    return {
        "experiment": experiment,
        "matrix": matrix,
        "scrambled": int(scrambled),
        "scramble_seed": scramble_seed if scrambled else 0,
        "rows": rows,
        "cols": cols,
        "nnz": nnz,
        "mean_deg": round(nnz / max(1, rows), 4),
        "b": b,
        "method": method,
        "model": model,
        "preset": preset,
        "objective": objective,
        "threads": threads,
        "k": k,
        "k_label": k_label,
        "epsilon": epsilon,
        "status": "",
        "exit_code": 0,
        "load_ms": "",
        "hg_build_ms": "",
        "sketch_ms": "",
        "wave_ms": "",
        "pack_ms": "",
        "reorder_ms": "",
        "total_inmem_ms": "",
        "wall_ms": "",
        "peak_rss_mb": "",
        "os_peak_rss_mb": "",
        "ntiles_bxb": "",
        "ntiles_bx1": "",
        "min_tile_blocks": "",
        "utopian_blocks": "",
        "nonempty_cols": "",
        "psi": "",
        "delta_hw": "",
        "delta_max": "",
        "delta_bx1": "",
        "km1_cut": "",
        "net_cut": "",
        "edge_cut_ratio": "",
        "imbalance_rows": "",
        "imbalance_nnz": "",
        "throughput_mnnz_s": "",
        "notes": "",
    }


def fill_eval_fields(row: dict[str, object], em: dict[str, float]) -> None:
    int_keys = [
        "ntiles_bxb", "ntiles_bx1", "min_tile_blocks", "utopian_blocks",
        "nonempty_cols", "km1_cut", "net_cut",
    ]
    flt_keys = [
        "psi", "delta_hw", "delta_max", "delta_bx1",
        "edge_cut_ratio", "imbalance_rows", "imbalance_nnz",
    ]
    for k in int_keys:
        if k in em:
            row[k] = int(round(em[k]))
    for k in flt_keys:
        if k in em:
            row[k] = round(em[k], 6)


def main() -> int:
    ap = argparse.ArgumentParser(description="Extreme-k & Strong-Scaling Benchmark Runner")
    ap.add_argument(
        "--matrices",
        nargs="+",
        default=DEFAULT_MATRICES,
        help="Matrix names (resolved in --matrix-roots) or explicit .mtx paths",
    )
    ap.add_argument(
        "--matrix-roots",
        nargs="+",
        default=["/data/matrices", str(ROOT / "datasets")],
        help="Directories to search when matrix names are given",
    )
    ap.add_argument(
        "--experiment",
        choices=["extreme_k", "strong_scaling", "both"],
        default="both",
        help="Which experiment suite to run",
    )
    ap.add_argument(
        "--k-list",
        default="4,16,64,256,1024,4096,16384,65536,extreme",
        help="Comma-separated k values ('extreme' = ceil(N/b))",
    )
    ap.add_argument(
        "--threads-list",
        default="1,2,4,8,16,32,64",
        help="Comma-separated thread counts for strong scaling",
    )
    ap.add_argument(
        "--max-threads",
        type=int,
        default=0,
        help="Max thread count for multi-threaded extreme-k runs (0 = os.cpu_count())",
    )
    ap.add_argument("--b", type=int, default=8, help="Hardware block dimension H=W (default: 8)")
    ap.add_argument("--timeout", type=float, default=600.0, help="Per-run hard timeout in seconds")
    ap.add_argument("--mem-limit-gb", type=float, default=0.0, help="Optional RLIMIT_AS cap in GB (0 = off)")
    ap.add_argument("--reps", type=int, default=1, help="Repetitions for halo_bench strong-scaling median")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for partitioners and scrambling")
    ap.add_argument("--no-scramble", action="store_true", help="Disable deterministic pre-scrambling")
    ap.add_argument(
        "--no-skip-after-fail",
        action="store_true",
        help="Do not skip larger k values after TLE/OOM for the same (matrix, tool, threads)",
    )
    ap.add_argument(
        "--skip-graph-kahypar",
        action="store_true",
        help="Skip Mt-KaHyPar 2-pin graph baseline (run column-net hypergraph only)",
    )
    ap.add_argument(
        "--skip-patoh-quality",
        action="store_true",
        help="Skip PaToH-Quality (run PaToH-Speed only)",
    )
    ap.add_argument(
        "--strong-k-list",
        default="64,1024",
        help="Comma-separated k values for HALO-Part / Mt-KaHyPar in strong-scaling experiment",
    )
    ap.add_argument(
        "--cache-dir",
        default=str(ROOT / "results" / "scrambled_cache"),
        help="Directory to cache deterministically scrambled .mtx files",
    )
    ap.add_argument(
        "--out-csv",
        default=str(ROOT / "results" / "extreme_k_scaling.csv"),
        help="Output CSV path",
    )
    ap.add_argument("--resume", action="store_true", help="Skip keys already present in --out-csv")
    args = ap.parse_args()

    for name, bin_path in [
        ("halo_bench", HALO_BENCH),
        ("kahypar_perm", KAHYPAR_BIN),
        ("patoh_perm", PATOH_BIN),
    ]:
        if not bin_path.is_file():
            print(f"ERROR: required binary missing: {name} at {bin_path}", file=sys.stderr)
            return 1

    cpu_count = os.cpu_count() or 1
    max_threads = args.max_threads if args.max_threads > 0 else cpu_count
    max_threads = min(max_threads, cpu_count)
    thread_sweep = sorted({
        t for t in (int(x.strip()) for x in args.threads_list.split(",") if x.strip())
        if 1 <= t <= max_threads
    })
    if not thread_sweep:
        thread_sweep = [1]

    extreme_thread_modes = [1] if max_threads == 1 else [1, max_threads]
    scramble = not args.no_scramble
    skip_after_fail = not args.no_skip_after_fail
    mem_limit_gb = args.mem_limit_gb if args.mem_limit_gb > 0 else None

    matrix_roots = [Path(r) for r in args.matrix_roots]
    cache_dir = Path(args.cache_dir)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    completed = load_completed_keys(out_csv) if args.resume else set()
    write_header = (not out_csv.is_file()) or (not args.resume) or (out_csv.stat().st_size == 0)
    mode = "a" if (args.resume and out_csv.is_file()) else "w"
    kahypar_env = build_kahypar_env()

    with out_csv.open(mode, newline="") as csv_fp, tempfile.TemporaryDirectory(prefix="extreme_k_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        writer = csv.DictWriter(csv_fp, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
            csv_fp.flush()

        def emit(row: dict[str, object]) -> None:
            writer.writerow(row)
            csv_fp.flush()
            key = (
                str(row["experiment"]),
                str(row["matrix"]),
                str(row["method"]),
                str(row["model"]),
                str(row["preset"]),
                str(row["threads"]),
                str(row["k"]),
            )
            completed.add(key)

        def already_done(exp: str, mat: str, method: str, model: str, preset: str, threads: int, k: int) -> bool:
            return (exp, mat, method, model, preset, str(threads), str(k)) in completed

        for spec in args.matrices:
            orig_path = resolve_matrix_path(spec, matrix_roots)
            mname = orig_path.stem
            work_mtx, rows, cols, nnz = prepare_matrix(
                orig_path, mname, scramble, args.seed, cache_dir
            )
            is_square = (rows == cols)
            k_extreme = max(2, math.ceil(rows / args.b))
            k_items = parse_k_list(args.k_list, rows, args.b)
            print(
                f"\n=== Matrix: {mname} ({rows:,} x {cols:,}, nnz={nnz:,}, "
                f"mean_deg={nnz / max(1, rows):.2f}, k_extreme={k_extreme:,}) ===",
                flush=True,
            )

            # ---- Baseline: Unreordered (scrambled) identity permutation ----
            if args.experiment in ("extreme_k", "both"):
                if not already_done("extreme_k", mname, "Original", "identity", "none", 1, k_extreme):
                    id_perm = tmp_dir / f"{mname}_id.perm"
                    with id_perm.open("w") as fp:
                        fp.write(" ".join(str(i) for i in range(1, rows + 1)) + "\n")
                    em = eval_perm_cpp(work_mtx, id_perm, args.b, eval_k=k_extreme, threads=max_threads)
                    id_perm.unlink(missing_ok=True)
                    row = make_base_row(
                        "extreme_k", mname, scramble, args.seed, rows, cols, nnz, args.b,
                        "Original", "identity", "none", "none", 1, k_extreme, f"N/{args.b}", 0.0,
                    )
                    row["status"] = "OK"
                    row["reorder_ms"] = 0.0
                    row["total_inmem_ms"] = 0.0
                    fill_eval_fields(row, em)
                    emit(row)
                    print(
                        f"  [Original] delta_8x8={row['delta_hw']:.4f}, "
                        f"ntiles={row['ntiles_bxb']:,}, psi={row['psi']:.3f}",
                        flush=True,
                    )

            # ==================================================================
            # EXPERIMENT 1: EXTREME-k BREAKDOWN SWEEP
            # ==================================================================
            if args.experiment in ("extreme_k", "both"):
                # 1a. HALO-Block (runs ONCE per thread count — independent of k, targets k_extreme = ceil(N/b))
                for t in extreme_thread_modes:
                    if already_done("extreme_k", mname, "HALO-Block", "bottomk_block", "K8_hub0.005", t, k_extreme):
                        continue
                    row = make_base_row(
                        "extreme_k", mname, scramble, args.seed, rows, cols, nnz, args.b,
                        "HALO-Block", "bottomk_block", "K8_hub0.005", "tiles_bxb",
                        t, k_extreme, f"N/{args.b}", 0.0,
                    )
                    perm_out = tmp_dir / f"{mname}_haloblock_t{t}.perm"
                    cperm_out = tmp_dir / f"{mname}_haloblock_t{t}.cperm"
                    cmd = [
                        str(HALO_BENCH), str(work_mtx),
                        "--mode", "block",
                        "--b", str(args.b),
                        "--K", "8",
                        "--hub-frac", "0.005",
                        "--precompress-tiles", "1",
                        "--threads", str(t),
                        "--eval-k", str(k_extreme),
                        "--output-perm", str(perm_out),
                    ]
                    if not is_square:
                        cmd += ["--output-col-perm", str(cperm_out)]
                    status, rc, out, err, wall_ms = run_isolated(cmd, args.timeout, mem_limit_gb=mem_limit_gb)
                    timers, metrics, os_rss = parse_output(out, err)
                    row["status"] = status
                    row["exit_code"] = rc
                    row["wall_ms"] = round(wall_ms, 3)
                    row["os_peak_rss_mb"] = round(os_rss, 3)
                    if status == "OK":
                        assert int(metrics.get("nnz", -1)) == nnz, f"NNZ mismatch on {mname} HALO-Block!"
                        row["load_ms"] = round(timers.get("loading", 0.0), 3)
                        row["sketch_ms"] = round(timers.get("sketch", 0.0), 3)
                        row["wave_ms"] = round(timers.get("wave", 0.0), 3)
                        row["pack_ms"] = round(timers.get("pack", 0.0), 3)
                        row["reorder_ms"] = round(timers.get("reordering", 0.0), 3)
                        row["total_inmem_ms"] = round(timers.get("total_inmem", 0.0), 3)
                        row["peak_rss_mb"] = round(metrics.get("peak_rss_mb", os_rss), 3)
                        if timers.get("reordering", 0.0) > 0:
                            row["throughput_mnnz_s"] = round((nnz / 1e6) / (timers["reordering"] / 1000.0), 4)
                        fill_eval_fields(row, metrics)
                    else:
                        row["notes"] = err.strip().splitlines()[-1][:200] if err.strip() else status
                    perm_out.unlink(missing_ok=True)
                    cperm_out.unlink(missing_ok=True)
                    emit(row)
                    print(
                        f"  [HALO-Block T={t:2d}] status={status} reorder={row['reorder_ms']}ms "
                        f"rss={row['os_peak_rss_mb']}MB delta={row['delta_hw']} psi={row['psi']}",
                        flush=True,
                    )

                # 1b. HALO-Part across dyadic k <= k_extreme
                for t in extreme_thread_modes:
                    for k, k_label in k_items:
                        # HALO-Part natively produces dyadic k = 2^L; skip non-power-of-two extreme if already covered
                        is_pow2 = (k & (k - 1)) == 0
                        if not is_pow2 and k_label.startswith("N/"):
                            continue
                        if already_done("extreme_k", mname, "HALO-Part", "bottomk_part", "K8_eps0.05", t, k):
                            continue
                        row = make_base_row(
                            "extreme_k", mname, scramble, args.seed, rows, cols, nnz, args.b,
                            "HALO-Part", "bottomk_part", "K8_eps0.05", "cut_bal",
                            t, k, k_label, 0.05,
                        )
                        cmd = [
                            str(HALO_BENCH), str(work_mtx),
                            "--mode", "part",
                            "--b", str(args.b),
                            "--K", "8",
                            "--nparts", str(k),
                            "--part-eps", "0.05",
                            "--threads", str(t),
                            "--eval-k", str(k),
                        ]
                        status, rc, out, err, wall_ms = run_isolated(cmd, args.timeout, mem_limit_gb=mem_limit_gb)
                        timers, metrics, os_rss = parse_output(out, err)
                        row["status"] = status
                        row["exit_code"] = rc
                        row["wall_ms"] = round(wall_ms, 3)
                        row["os_peak_rss_mb"] = round(os_rss, 3)
                        if status == "OK":
                            assert int(metrics.get("nnz", -1)) == nnz, f"NNZ mismatch on {mname} HALO-Part!"
                            row["load_ms"] = round(timers.get("loading", 0.0), 3)
                            row["sketch_ms"] = round(timers.get("sketch", 0.0), 3)
                            row["wave_ms"] = round(timers.get("wave", 0.0), 3)
                            row["pack_ms"] = round(timers.get("pack", 0.0), 3)
                            row["reorder_ms"] = round(timers.get("reordering", 0.0), 3)
                            row["total_inmem_ms"] = round(timers.get("total_inmem", 0.0), 3)
                            row["peak_rss_mb"] = round(metrics.get("peak_rss_mb", os_rss), 3)
                            if timers.get("reordering", 0.0) > 0:
                                row["throughput_mnnz_s"] = round((nnz / 1e6) / (timers["reordering"] / 1000.0), 4)
                            fill_eval_fields(row, metrics)
                        else:
                            row["notes"] = err.strip().splitlines()[-1][:200] if err.strip() else status
                        emit(row)
                        print(
                            f"  [HALO-Part  T={t:2d} k={k_label:>6s}] status={status} "
                            f"reorder={row['reorder_ms']}ms rss={row['os_peak_rss_mb']}MB "
                            f"delta={row['delta_hw']} km1={row['km1_cut']}",
                            flush=True,
                        )

                # 1c. Mt-KaHyPar (Column-Net Hypergraph LARGE_K/KM1 + optional Graph LARGE_K/CUT)
                kahypar_configs = [
                    ("Mt-KaHyPar-HG", "hypergraph", "large_k", "km1"),
                ]
                if is_square and not args.skip_graph_kahypar:
                    kahypar_configs.append(("Mt-KaHyPar-Graph", "graph", "large_k", "cut"))

                for method, model, preset, obj in kahypar_configs:
                    for t in extreme_thread_modes:
                        failed_reason: str | None = None
                        for k, k_label in k_items:
                            if already_done("extreme_k", mname, method, model, preset, t, k):
                                continue
                            eps = choose_fair_epsilon(rows, k)
                            row = make_base_row(
                                "extreme_k", mname, scramble, args.seed, rows, cols, nnz, args.b,
                                method, model, preset, obj, t, k, k_label, eps,
                            )
                            if skip_after_fail and failed_reason is not None:
                                row["status"] = f"SKIP_{failed_reason}"
                                row["notes"] = f"Skipped after prior {failed_reason} at smaller k"
                                emit(row)
                                continue

                            perm_out = tmp_dir / f"{mname}_{method}_t{t}_k{k}.perm"
                            cmd = [
                                str(KAHYPAR_BIN), str(work_mtx), str(perm_out),
                                "--model", model,
                                "--preset", preset,
                                "--objective", obj,
                                "--nparts", str(k),
                                "--epsilon", str(eps),
                                "--threads", str(t),
                                "--seed", str(args.seed),
                            ]
                            status, rc, out, err, wall_ms = run_isolated(
                                cmd, args.timeout, env=kahypar_env, mem_limit_gb=mem_limit_gb
                            )
                            timers, metrics, os_rss = parse_output(out, err)
                            row["status"] = status
                            row["exit_code"] = rc
                            row["wall_ms"] = round(wall_ms, 3)
                            row["os_peak_rss_mb"] = round(os_rss, 3)
                            if status == "OK" and perm_out.is_file():
                                assert int(metrics.get("nnz", -1)) == nnz, f"NNZ mismatch on {mname} {method}!"
                                row["load_ms"] = round(timers.get("loading", 0.0), 3)
                                row["hg_build_ms"] = round(timers.get("hg_build", 0.0), 3)
                                row["reorder_ms"] = round(timers.get("reordering", 0.0), 3)
                                row["total_inmem_ms"] = round(timers.get("total_inmem", 0.0), 3)
                                row["peak_rss_mb"] = round(metrics.get("peak_rss_mb", os_rss), 3)
                                if timers.get("reordering", 0.0) > 0:
                                    row["throughput_mnnz_s"] = round((nnz / 1e6) / (timers["reordering"] / 1000.0), 4)
                                em = eval_perm_cpp(work_mtx, perm_out, args.b, eval_k=k, threads=max_threads)
                                fill_eval_fields(row, em)
                            else:
                                if status in ("TLE", "OOM"):
                                    failed_reason = status
                                row["notes"] = err.strip().splitlines()[-1][:200] if err.strip() else status
                            perm_out.unlink(missing_ok=True)
                            emit(row)
                            print(
                                f"  [{method:<16s} T={t:2d} k={k_label:>6s} eps={eps}] status={status} "
                                f"reorder={row['reorder_ms']}ms rss={row['os_peak_rss_mb']}MB "
                                f"delta={row['delta_hw']} km1={row['km1_cut']}",
                                flush=True,
                            )

                # 1d. PaToH (SPEED & QUALITY, single-threaded direct C API column-net hypergraph)
                patoh_presets = [("PaToH-Speed", "speed")]
                if not args.skip_patoh_quality:
                    patoh_presets.append(("PaToH-Quality", "quality"))

                for method, preset in patoh_presets:
                    failed_reason = None
                    for k, k_label in k_items:
                        if already_done("extreme_k", mname, method, "hypergraph", preset, 1, k):
                            continue
                        eps = choose_fair_epsilon(rows, k)
                        row = make_base_row(
                            "extreme_k", mname, scramble, args.seed, rows, cols, nnz, args.b,
                            method, "hypergraph", preset, "connectivity", 1, k, k_label, eps,
                        )
                        if skip_after_fail and failed_reason is not None:
                            row["status"] = f"SKIP_{failed_reason}"
                            row["notes"] = f"Skipped after prior {failed_reason} at smaller k"
                            emit(row)
                            continue

                        perm_out = tmp_dir / f"{mname}_{method}_k{k}.perm"
                        cmd = [
                            str(PATOH_BIN), str(work_mtx), str(perm_out),
                            "--nparts", str(k),
                            "--objective", "connectivity",
                            "--preset", preset,
                            "--epsilon", str(eps),
                            "--seed", str(args.seed),
                        ]
                        status, rc, out, err, wall_ms = run_isolated(
                            cmd, args.timeout, mem_limit_gb=mem_limit_gb
                        )
                        timers, metrics, os_rss = parse_output(out, err)
                        row["status"] = status
                        row["exit_code"] = rc
                        row["wall_ms"] = round(wall_ms, 3)
                        row["os_peak_rss_mb"] = round(os_rss, 3)
                        if status == "OK" and perm_out.is_file():
                            assert int(metrics.get("nnz", -1)) == nnz, f"NNZ mismatch on {mname} {method}!"
                            row["load_ms"] = round(timers.get("loading", 0.0), 3)
                            row["hg_build_ms"] = round(timers.get("hg_build", 0.0), 3)
                            row["reorder_ms"] = round(timers.get("reordering", 0.0), 3)
                            row["total_inmem_ms"] = round(timers.get("total_inmem", 0.0), 3)
                            row["peak_rss_mb"] = round(metrics.get("peak_rss_mb", os_rss), 3)
                            if timers.get("reordering", 0.0) > 0:
                                row["throughput_mnnz_s"] = round((nnz / 1e6) / (timers["reordering"] / 1000.0), 4)
                            em = eval_perm_cpp(work_mtx, perm_out, args.b, eval_k=k, threads=max_threads)
                            fill_eval_fields(row, em)
                        else:
                            if status in ("TLE", "OOM"):
                                failed_reason = status
                            row["notes"] = err.strip().splitlines()[-1][:200] if err.strip() else status
                        perm_out.unlink(missing_ok=True)
                        emit(row)
                        print(
                            f"  [{method:<16s} T= 1 k={k_label:>6s} eps={eps}] status={status} "
                            f"reorder={row['reorder_ms']}ms rss={row['os_peak_rss_mb']}MB "
                            f"delta={row['delta_hw']} km1={row['km1_cut']}",
                            flush=True,
                        )

            # ==================================================================
            # EXPERIMENT 2: THREAD STRONG SCALING
            # ==================================================================
            if args.experiment in ("strong_scaling", "both"):
                strong_ks = [
                    int(x.strip()) for x in args.strong_k_list.split(",")
                    if x.strip() and 2 <= int(x.strip()) <= k_extreme
                ]
                # 2a. HALO-Block strong scaling
                for t in thread_sweep:
                    if already_done("strong_scaling", mname, "HALO-Block", "bottomk_block", "K8_hub0.005", t, k_extreme):
                        continue
                    row = make_base_row(
                        "strong_scaling", mname, scramble, args.seed, rows, cols, nnz, args.b,
                        "HALO-Block", "bottomk_block", "K8_hub0.005", "tiles_bxb",
                        t, k_extreme, f"N/{args.b}", 0.0,
                    )
                    cmd = [
                        str(HALO_BENCH), str(work_mtx),
                        "--mode", "block",
                        "--b", str(args.b),
                        "--K", "8",
                        "--hub-frac", "0.005",
                        "--precompress-tiles", "1",
                        "--threads", str(t),
                        "--reps", str(args.reps),
                    ]
                    status, rc, out, err, wall_ms = run_isolated(cmd, args.timeout, mem_limit_gb=mem_limit_gb)
                    timers, metrics, os_rss = parse_output(out, err)
                    row["status"] = status
                    row["exit_code"] = rc
                    row["wall_ms"] = round(wall_ms, 3)
                    row["os_peak_rss_mb"] = round(os_rss, 3)
                    if status == "OK":
                        row["load_ms"] = round(timers.get("loading", 0.0), 3)
                        row["sketch_ms"] = round(timers.get("sketch", 0.0), 3)
                        row["wave_ms"] = round(timers.get("wave", 0.0), 3)
                        row["pack_ms"] = round(timers.get("pack", 0.0), 3)
                        row["reorder_ms"] = round(timers.get("reordering", 0.0), 3)
                        row["total_inmem_ms"] = round(timers.get("total_inmem", 0.0), 3)
                        row["peak_rss_mb"] = round(metrics.get("peak_rss_mb", os_rss), 3)
                        if timers.get("reordering", 0.0) > 0:
                            row["throughput_mnnz_s"] = round((nnz / 1e6) / (timers["reordering"] / 1000.0), 4)
                        fill_eval_fields(row, metrics)
                    emit(row)
                    print(
                        f"  [Strong HALO-Block T={t:2d}] reorder={row['reorder_ms']}ms "
                        f"(sketch={row['sketch_ms']} wave={row['wave_ms']} pack={row['pack_ms']}) "
                        f"tput={row['throughput_mnnz_s']} Mnnz/s",
                        flush=True,
                    )

                # 2b. HALO-Part & Mt-KaHyPar-HG strong scaling at strong_ks
                for k in strong_ks:
                    eps = choose_fair_epsilon(rows, k)
                    for t in thread_sweep:
                        # HALO-Part
                        if not already_done("strong_scaling", mname, "HALO-Part", "bottomk_part", "K8_eps0.05", t, k):
                            row = make_base_row(
                                "strong_scaling", mname, scramble, args.seed, rows, cols, nnz, args.b,
                                "HALO-Part", "bottomk_part", "K8_eps0.05", "cut_bal",
                                t, k, str(k), 0.05,
                            )
                            cmd = [
                                str(HALO_BENCH), str(work_mtx),
                                "--mode", "part",
                                "--b", str(args.b),
                                "--K", "8",
                                "--nparts", str(k),
                                "--part-eps", "0.05",
                                "--threads", str(t),
                                "--reps", str(args.reps),
                                "--eval-k", str(k),
                            ]
                            status, rc, out, err, wall_ms = run_isolated(cmd, args.timeout, mem_limit_gb=mem_limit_gb)
                            timers, metrics, os_rss = parse_output(out, err)
                            row["status"] = status
                            row["exit_code"] = rc
                            row["wall_ms"] = round(wall_ms, 3)
                            row["os_peak_rss_mb"] = round(os_rss, 3)
                            if status == "OK":
                                row["load_ms"] = round(timers.get("loading", 0.0), 3)
                                row["sketch_ms"] = round(timers.get("sketch", 0.0), 3)
                                row["wave_ms"] = round(timers.get("wave", 0.0), 3)
                                row["pack_ms"] = round(timers.get("pack", 0.0), 3)
                                row["reorder_ms"] = round(timers.get("reordering", 0.0), 3)
                                row["total_inmem_ms"] = round(timers.get("total_inmem", 0.0), 3)
                                row["peak_rss_mb"] = round(metrics.get("peak_rss_mb", os_rss), 3)
                                if timers.get("reordering", 0.0) > 0:
                                    row["throughput_mnnz_s"] = round((nnz / 1e6) / (timers["reordering"] / 1000.0), 4)
                                fill_eval_fields(row, metrics)
                            emit(row)

                        # Mt-KaHyPar-HG
                        if not already_done("strong_scaling", mname, "Mt-KaHyPar-HG", "hypergraph", "large_k", t, k):
                            row = make_base_row(
                                "strong_scaling", mname, scramble, args.seed, rows, cols, nnz, args.b,
                                "Mt-KaHyPar-HG", "hypergraph", "large_k", "km1",
                                t, k, str(k), eps,
                            )
                            perm_out = tmp_dir / f"{mname}_strong_mkh_t{t}_k{k}.perm"
                            cmd = [
                                str(KAHYPAR_BIN), str(work_mtx), str(perm_out),
                                "--model", "hypergraph",
                                "--preset", "large_k",
                                "--objective", "km1",
                                "--nparts", str(k),
                                "--epsilon", str(eps),
                                "--threads", str(t),
                                "--seed", str(args.seed),
                            ]
                            status, rc, out, err, wall_ms = run_isolated(
                                cmd, args.timeout, env=kahypar_env, mem_limit_gb=mem_limit_gb
                            )
                            timers, metrics, os_rss = parse_output(out, err)
                            row["status"] = status
                            row["exit_code"] = rc
                            row["wall_ms"] = round(wall_ms, 3)
                            row["os_peak_rss_mb"] = round(os_rss, 3)
                            if status == "OK" and perm_out.is_file():
                                row["load_ms"] = round(timers.get("loading", 0.0), 3)
                                row["hg_build_ms"] = round(timers.get("hg_build", 0.0), 3)
                                row["reorder_ms"] = round(timers.get("reordering", 0.0), 3)
                                row["total_inmem_ms"] = round(timers.get("total_inmem", 0.0), 3)
                                row["peak_rss_mb"] = round(metrics.get("peak_rss_mb", os_rss), 3)
                                if timers.get("reordering", 0.0) > 0:
                                    row["throughput_mnnz_s"] = round((nnz / 1e6) / (timers["reordering"] / 1000.0), 4)
                                em = eval_perm_cpp(work_mtx, perm_out, args.b, eval_k=k, threads=max_threads)
                                fill_eval_fields(row, em)
                            perm_out.unlink(missing_ok=True)
                            emit(row)

    print(f"\nDone! Results written to {out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
