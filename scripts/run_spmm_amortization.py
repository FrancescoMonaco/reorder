#!/usr/bin/env python3
"""
End-to-End GPU SpMM / BSR Speedup & Reordering Amortization Benchmark
=====================================================================
Evaluates downstream GPU SpMM kernel latency, format-conversion overhead,
block-storage density, and end-to-end reordering amortization break-even
iterations (I*) across HALO-Block, HALO-Part, and state-of-the-art graph /
hypergraph reorderers on NVIDIA Hopper (H200) GPUs.

Strict-reviewer design:
  1. Deterministic pre-scramble (seed=42, default ON) in ephemeral /tmp
     (zero home-directory quota usage; cleaned immediately per matrix).
  2. Exact separation of:
       - reorder_ms     : pure in-memory CPU reordering/partitioning time
       - convert_ms     : GPU CSR -> BSR / Tensor Core format conversion time
       - spmm_median_ms : per-iteration SpMM kernel latency (CUDA events,
                          warmed-up GPU context)
  3. Comprehensive GPU kernel coverage:
       - Native CUDA 13.x Generic cuSPARSE CSR (FP32 & FP16) and BSR
         (8x8 & 16x16, FP32 & FP16 Tensor Cores) via build/cusparse_spmm_bench
       - FlashSparse (FP16 TC, 8x8 mode 8_1 & 16x8 mode 16_1)
       - DTC-SpMM (TF32/FP32 TC, 16x8 tiles)
       - AccSpMM (TF32 TC, PPoPP'25)
       - ASpT (FP32 adaptive sparse tiling)
  4. Transparent amortization break-even math:
       - breakeven_iters_same         = ceil(reorder_ms / (T_k_orig - T_k_reord))
       - breakeven_iters_vs_csr_prec  = ceil((reorder_ms + convert_ms) / (T_csr_prec_orig - T_k_reord))
       - breakeven_iters_vs_csr32     = ceil((reorder_ms + convert_ms) / (T_csr32_orig - T_k_reord))
  5. Transparent OK / TLE / OOM / ERR status logging with --resume and --retry-err.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HALO_BENCH = ROOT / "build" / "halo_bench"
CUSPARSE_BENCH = ROOT / "build" / "cusparse_spmm_bench"
OPS_DIR = ROOT / "include" / "external" / "Reordering-for-blocks" / "operators"
KAHYPAR_DIR = ROOT / "include" / "external" / "Reordering-for-blocks" / "MtxPerm" / "KAHYPAR"
KAHYPAR_BIN = KAHYPAR_DIR / "build" / "kahypar_perm"
SPARSEBASE_BIN_DIR = (
    ROOT / "include" / "external" / "Reordering-for-blocks" / "MtxPerm"
    / "SPARSEBASE" / "build"
)
PATOH_BIN = SPARSEBASE_BIN_DIR / "patoh_perm"
METIS_BIN = SPARSEBASE_BIN_DIR / "metis_part_perm"
RCM_BIN = SPARSEBASE_BIN_DIR / "rcm_perm"
RABBIT_BIN = SPARSEBASE_BIN_DIR / "rabbit_perm"
SPUTNIK_LIB_DIR = OPS_DIR / "DTC-SpMM" / "third_party" / "sputnik" / "build" / "sputnik"

DEFAULT_MATRICES = [
    "nd12k",
    "coPapersCiteseer",
    "Long_Coup_dt0",
    "nlpkkt120",
    "ljournal-2008",
    "wb-edu",
    "kron_g500-logn20",
]

ALL_METHODS = [
    "Original",
    "HALO-Block",
    "HALO-Part-utop",
    "HALO-Part-k64",
    "RCM",
    "Rabbit",
    "METIS-k64",
    "Mt-KaHyPar-HG-k64",
    "Mt-KaHyPar-HG-utop",
    "Mt-KaHyPar-HG-ext",
    "PaToH-Speed-k64",
    "PaToH-Speed-ext",
]

RECTANGULAR_METHODS = [
    "Original",
    "HALO-Block",
    "HALO-Part-utop",
    "HALO-Part-k64",
    "Mt-KaHyPar-HG-k64",
    "Mt-KaHyPar-HG-utop",
    "Mt-KaHyPar-HG-ext",
    "PaToH-Speed-k64",
    "PaToH-Speed-ext",
]

CUSPARSE_KERNELS = [
    "cusparse_csr_fp32",
    "cusparse_csr_fp16",
    "cusparse_bsr8_fp32",
    "cusparse_bsr8_fp16",
    "cusparse_bsr16_fp32",
    "cusparse_bsr16_fp16",
]

EXT_KERNELS = [
    "flashsparse_8x8",
    "flashsparse_16x8",
    "dtc_spmm",
    "accspmm",
    "aspt",
]

ALL_KERNELS = CUSPARSE_KERNELS + EXT_KERNELS

KERNEL_PRECISION = {
    "cusparse_csr_fp32": "fp32",
    "cusparse_csr_fp16": "fp16",
    "cusparse_bsr8_fp32": "fp32",
    "cusparse_bsr8_fp16": "fp16",
    "cusparse_bsr16_fp32": "fp32",
    "cusparse_bsr16_fp16": "fp16",
    "flashsparse_8x8": "fp16",
    "flashsparse_16x8": "fp16",
    "dtc_spmm": "tf32",
    "accspmm": "tf32",
    "aspt": "fp32",
}

KERNEL_BLOCKSIZE = {
    "cusparse_csr_fp32": 1,
    "cusparse_csr_fp16": 1,
    "cusparse_bsr8_fp32": 8,
    "cusparse_bsr8_fp16": 8,
    "cusparse_bsr16_fp32": 16,
    "cusparse_bsr16_fp16": 16,
    "flashsparse_8x8": 8,
    "flashsparse_16x8": 16,
    "dtc_spmm": 16,
    "accspmm": 16,
    "aspt": 32,
}

CSV_FIELDS = [
    "matrix",
    "scrambled",
    "scramble_seed",
    "rows",
    "cols",
    "nnz",
    "perm_type",
    "method",
    "threads",
    "k",
    "reorder_status",
    "reorder_ms",
    "reorder_total_inmem_ms",
    "kernel",
    "precision",
    "block_size",
    "n_cols",
    "kernel_status",
    "convert_ms",
    "spmm_median_ms",
    "spmm_mean_ms",
    "gflops",
    "nnzb",
    "block_density",
    "fill_in",
    "format_mem_mb",
    "speedup_vs_orig_same",
    "speedup_vs_orig_csr_prec",
    "speedup_vs_orig_csr32",
    "breakeven_iters_same",
    "breakeven_iters_vs_csr_prec",
    "breakeven_iters_vs_csr32",
    "notes",
]

RE_TIMER = re.compile(r"<Timer>\[([^\]]+)\]\s+([0-9eE.+\-]+)\s*ms")
RE_METRIC = re.compile(r"<Metric>\[([^\]]+)\]\s+([0-9eE.+\-]+)")
RE_RESULT = re.compile(r"^RESULT\s+(.*)$")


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


def build_gpu_env(gpu_id: int | None) -> dict[str, str]:
    env = os.environ.copy()
    if gpu_id is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    if SPUTNIK_LIB_DIR.is_dir():
        cur = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{SPUTNIK_LIB_DIR}:{cur}" if cur else str(SPUTNIK_LIB_DIR)
    return env


def resolve_matrix_path(spec: str, matrix_roots: list[Path]) -> Path:
    p = Path(spec)
    if p.is_file():
        return p.resolve()

    target_name = spec if spec.endswith(".mtx") else f"{spec}.mtx"
    stem = spec[:-4] if spec.endswith(".mtx") else spec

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
        for cand in [
            root / target_name,
            root / stem / target_name,
            root / "datasets" / stem / target_name,
            root / "standard" / target_name,
            root / "extended" / target_name,
            root / "ai" / target_name,
        ]:
            if cand.is_file():
                return cand.resolve()

    raise FileNotFoundError(f"Could not resolve matrix '{spec}' in {matrix_roots}")


def run_cmd(cmd: list[str], timeout: int, env: dict[str, str] | None = None) -> tuple[str, int, str, str]:
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        out = res.stdout or ""
        err = res.stderr or ""
        combined = (out + "\n" + err).lower()
        if res.returncode != 0:
            if "out of memory" in combined or "bad_alloc" in combined or res.returncode in (-9, 137):
                return "OOM", res.returncode, out, err
            return "ERR", res.returncode, out, err
        return "OK", 0, out, err
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode(errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode(errors="ignore") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return "TLE", -1, out, err


def parse_timers_and_metrics(text: str) -> tuple[dict[str, float], dict[str, float]]:
    timers: dict[str, float] = {}
    metrics: dict[str, float] = {}
    for k, v in RE_TIMER.findall(text):
        timers[k] = float(v)
    for k, v in RE_METRIC.findall(text):
        metrics[k] = float(v)
    return timers, metrics


def prepare_matrix(
    raw_mtx: Path,
    work_dir: Path,
    scramble: bool,
    seed: int,
) -> tuple[Path, int, int, int]:
    """Scramble (or pass through) raw_mtx into ephemeral work_dir via halo_bench."""
    if not scramble:
        # Read MatrixMarket dimensions directly without scrambling
        rows = cols = nnz = 0
        with raw_mtx.open("r") as f:
            for line in f:
                if line.startswith("%") or not line.strip():
                    continue
                parts = line.split()
                rows, cols, nnz = int(parts[0]), int(parts[1]), int(parts[2])
                break
        return raw_mtx, rows, cols, nnz

    out_mtx = work_dir / f"{raw_mtx.stem}_input.mtx"
    cmd = [
        str(HALO_BENCH),
        str(raw_mtx),
        "--dump-scrambled",
        str(out_mtx),
        "--scramble-seed",
        str(seed),
    ]
    status, rc, out, err = run_cmd(cmd, timeout=600)
    if status != "OK" or not out_mtx.is_file():
        raise RuntimeError(f"Failed to prepare {raw_mtx}: status={status} rc={rc}\n{err[-500:]}")
    _, metrics = parse_timers_and_metrics(out + "\n" + err)
    rows = int(metrics.get("rows", 0))
    cols = int(metrics.get("cols", 0))
    nnz = int(metrics.get("nnz", 0))
    if rows <= 0 or cols <= 0:
        # Parse header directly as fallback
        with out_mtx.open("r") as f:
            for line in f:
                if line.startswith("%") or not line.strip():
                    continue
                parts = line.split()
                rows, cols, nnz = int(parts[0]), int(parts[1]), int(parts[2])
                break
    return out_mtx, rows, cols, nnz


def combine_two_sided_perm(row_perm_path: Path, col_perm_path: Path | None, out_path: Path) -> None:
    row_line = row_perm_path.read_text().strip()
    if col_perm_path is not None and col_perm_path.is_file():
        col_line = col_perm_path.read_text().strip()
        if col_line and col_line != row_line:
            out_path.write_text(row_line + "\n" + col_line + "\n")
            return
    out_path.write_text(row_line + "\n")


def compute_epsilon(rows: int, k: int) -> float:
    return 0.25 if (0.03 * (rows / max(1, k)) < 1.0) else 0.03


def compute_k_utopian(rows: int, cols: int, nnz: int, b: int = 8) -> int:
    """Self-tuned utopian diagonal-block partition count:
    k*_utop = clamp(ceil(N * M / nnz), 2, ceil(N / b)).
    """
    k_max = max(2, (rows + b - 1) // b)
    if nnz <= 0:
        return k_max
    k_raw = (rows * cols + nnz - 1) // nnz
    return max(2, min(k_max, int(k_raw)))


def run_reorderer(
    method: str,
    input_mtx: Path,
    rows: int,
    cols: int,
    nnz: int,
    threads: int,
    work_dir: Path,
    timeout: int,
) -> dict[str, object]:
    """Run one reorderer into ephemeral work_dir and return perm_path + reorder timing."""
    if method == "Original":
        return {
            "status": "OK",
            "perm_path": None,
            "k": 1,
            "threads": 1,
            "reorder_ms": 0.0,
            "total_inmem_ms": 0.0,
            "notes": "",
        }

    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", method)
    perm_out = work_dir / f"{safe_name}.perm"
    rperm_tmp = work_dir / f"{safe_name}.rperm"
    cperm_tmp = work_dir / f"{safe_name}.cperm"
    k_ext = max(2, (rows + 7) // 8)
    k_utop = compute_k_utopian(rows, cols, nnz, b=8)
    k_ext16 = max(2, (rows + 15) // 16)
    k_utop16 = compute_k_utopian(rows, cols, nnz, b=16)

    if method in ("HALO-Block", "HALO-Block-b16"):
        b_val = 16 if method.endswith("-b16") else 8
        k_blk = k_ext16 if b_val == 16 else k_ext
        cmd = [
            str(HALO_BENCH), str(input_mtx),
            "--mode", "block",
            "--b", str(b_val), "--K", "8",
            "--threads", str(threads),
            "--reps", "1",
            "--output-perm", str(rperm_tmp),
            "--output-col-perm", str(cperm_tmp),
        ]
        status, rc, out, err = run_cmd(cmd, timeout=timeout)
        timers, _ = parse_timers_and_metrics(out + "\n" + err)
        if status == "OK" and rperm_tmp.is_file():
            combine_two_sided_perm(rperm_tmp, cperm_tmp if cperm_tmp.is_file() else None, perm_out)
        rperm_tmp.unlink(missing_ok=True)
        cperm_tmp.unlink(missing_ok=True)
        reord_ms = timers.get("reordering", timers.get("total", float("nan")))
        return {
            "status": status,
            "perm_path": perm_out if status == "OK" else None,
            "k": k_blk,
            "threads": threads,
            "reorder_ms": reord_ms,
            "total_inmem_ms": reord_ms,
            "notes": "" if status == "OK" else err.strip().splitlines()[-1][:120] if err.strip() else f"rc={rc}",
        }

    if method in ("HALO-Part-k64", "HALO-Part-utop", "HALO-Part-utop-b16"):
        b_val = 16 if method.endswith("-b16") else 8
        if method == "HALO-Part-utop-b16":
            k_val = k_utop16
        elif method == "HALO-Part-utop":
            k_val = k_utop
        else:
            k_val = min(64, max(2, rows // 8))
        eps = compute_epsilon(rows, k_val)
        cmd = [
            str(HALO_BENCH), str(input_mtx),
            "--mode", "part",
            "--part-algo", "auto",
            "--part-leaf-pack", "1",
            "--nparts", str(k_val),
            "--part-eps", f"{eps:.4f}",
            "--b", str(b_val), "--K", "8",
            "--threads", str(threads),
            "--reps", "1",
            "--output-perm", str(rperm_tmp),
            "--output-col-perm", str(cperm_tmp),
        ]
        status, rc, out, err = run_cmd(cmd, timeout=timeout)
        timers, _ = parse_timers_and_metrics(out + "\n" + err)
        if status == "OK" and rperm_tmp.is_file():
            combine_two_sided_perm(rperm_tmp, cperm_tmp if cperm_tmp.is_file() else None, perm_out)
        rperm_tmp.unlink(missing_ok=True)
        cperm_tmp.unlink(missing_ok=True)
        reord_ms = timers.get("reordering", timers.get("total", float("nan")))
        return {
            "status": status,
            "perm_path": perm_out if status == "OK" else None,
            "k": k_val,
            "threads": threads,
            "reorder_ms": reord_ms,
            "total_inmem_ms": reord_ms,
            "notes": "" if status == "OK" else err.strip().splitlines()[-1][:120] if err.strip() else f"rc={rc}",
        }

    if method == "RCM":
        cmd = [str(RCM_BIN), str(input_mtx), str(perm_out)]
        status, rc, out, err = run_cmd(cmd, timeout=timeout)
        timers, _ = parse_timers_and_metrics(out + "\n" + err)
        reord_ms = timers.get("reordering", timers.get("rcm", float("nan")))
        return {
            "status": status,
            "perm_path": perm_out if (status == "OK" and perm_out.is_file()) else None,
            "k": 1,
            "threads": 1,
            "reorder_ms": reord_ms,
            "total_inmem_ms": reord_ms,
            "notes": "" if status == "OK" else err.strip().splitlines()[-1][:120] if err.strip() else f"rc={rc}",
        }

    if method == "Rabbit":
        cmd = [str(RABBIT_BIN), str(input_mtx), str(perm_out)]
        status, rc, out, err = run_cmd(cmd, timeout=timeout)
        timers, _ = parse_timers_and_metrics(out + "\n" + err)
        reord_ms = timers.get("reordering", timers.get("rabbit", float("nan")))
        return {
            "status": status,
            "perm_path": perm_out if (status == "OK" and perm_out.is_file()) else None,
            "k": 1,
            "threads": 1,
            "reorder_ms": reord_ms,
            "total_inmem_ms": reord_ms,
            "notes": "" if status == "OK" else err.strip().splitlines()[-1][:120] if err.strip() else f"rc={rc}",
        }

    if method in ("METIS-k64", "METIS-utop"):
        k_val = k_utop if method == "METIS-utop" else min(64, max(2, rows // 8))
        cmd = [
            str(METIS_BIN), str(input_mtx), str(perm_out),
            "--nparts", str(k_val),
            "--objtype", "cut",
        ]
        status, rc, out, err = run_cmd(cmd, timeout=timeout)
        timers, _ = parse_timers_and_metrics(out + "\n" + err)
        reord_ms = timers.get("reordering", timers.get("metis", float("nan")))
        hg_ms = timers.get("graph_build", 0.0)
        return {
            "status": status,
            "perm_path": perm_out if (status == "OK" and perm_out.is_file()) else None,
            "k": k_val,
            "threads": 1,
            "reorder_ms": reord_ms,
            "total_inmem_ms": (reord_ms + hg_ms) if not math.isnan(reord_ms) else float("nan"),
            "notes": "" if status == "OK" else err.strip().splitlines()[-1][:120] if err.strip() else f"rc={rc}",
        }

    if method in ("Mt-KaHyPar-HG-k64", "Mt-KaHyPar-HG-utop", "Mt-KaHyPar-HG-utop-b16", "Mt-KaHyPar-HG-ext"):
        if method.endswith("k64"):
            k_val = min(64, max(2, rows // 8))
        elif method.endswith("utop-b16"):
            k_val = k_utop16
        elif method.endswith("utop"):
            k_val = k_utop
        else:
            k_val = k_ext
        eps = compute_epsilon(rows, k_val)
        cmd = [
            str(KAHYPAR_BIN), str(input_mtx), str(perm_out),
            "--model", "hypergraph",
            "--preset", "large_k",
            "--objective", "km1",
            "--nparts", str(k_val),
            "--epsilon", f"{eps:.4f}",
            "--threads", str(threads),
            "--seed", "42",
        ]
        status, rc, out, err = run_cmd(cmd, timeout=timeout, env=build_kahypar_env())
        timers, _ = parse_timers_and_metrics(out + "\n" + err)
        reord_ms = timers.get("reordering", float("nan"))
        hg_ms = timers.get("hypergraph_build", 0.0)
        return {
            "status": status,
            "perm_path": perm_out if (status == "OK" and perm_out.is_file()) else None,
            "k": k_val,
            "threads": threads,
            "reorder_ms": reord_ms,
            "total_inmem_ms": (reord_ms + hg_ms) if not math.isnan(reord_ms) else float("nan"),
            "notes": "" if status == "OK" else err.strip().splitlines()[-1][:120] if err.strip() else f"rc={rc}",
        }

    if method in ("PaToH-Speed-k64", "PaToH-Speed-ext"):
        k_val = min(64, max(2, rows // 8)) if method.endswith("k64") else k_ext
        eps = compute_epsilon(rows, k_val)
        cmd = [
            str(PATOH_BIN), str(input_mtx), str(perm_out),
            "--nparts", str(k_val),
            "--objective", "connectivity",
            "--preset", "speed",
            "--epsilon", f"{eps:.4f}",
            "--seed", "42",
        ]
        status, rc, out, err = run_cmd(cmd, timeout=timeout)
        timers, _ = parse_timers_and_metrics(out + "\n" + err)
        reord_ms = timers.get("reordering", float("nan"))
        hg_ms = timers.get("hypergraph_build", 0.0)
        return {
            "status": status,
            "perm_path": perm_out if (status == "OK" and perm_out.is_file()) else None,
            "k": k_val,
            "threads": 1,
            "reorder_ms": reord_ms,
            "total_inmem_ms": (reord_ms + hg_ms) if not math.isnan(reord_ms) else float("nan"),
            "notes": "" if status == "OK" else err.strip().splitlines()[-1][:120] if err.strip() else f"rc={rc}",
        }

    raise ValueError(f"Unknown method: {method}")


def run_cusparse_suite(
    input_mtx: Path,
    perm_path: Path | None,
    perm_type: str,
    n_cols: int,
    warmup: int,
    iters: int,
    timeout: int,
    env: dict[str, str],
) -> dict[str, dict[str, object]]:
    """Run all native CUDA 13.x Generic cuSPARSE CSR/BSR kernels in a single process."""
    cmd = [
        str(CUSPARSE_BENCH), str(input_mtx),
        "--mode", "all",
        "--n-cols", str(n_cols),
        "--warmup", str(warmup),
        "--iters", str(iters),
    ]
    if perm_path is not None:
        cmd += ["--perm", str(perm_path), "--perm-type", perm_type]

    status, rc, out, err = run_cmd(cmd, timeout=timeout, env=env)
    results: dict[str, dict[str, object]] = {}

    for line in out.splitlines():
        m = RE_RESULT.match(line.strip())
        if not m:
            continue
        kv: dict[str, str] = {}
        for tok in m.group(1).split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k] = v
        kname = kv.get("kernel", "")
        if not kname:
            continue
        if kv.get("status") in ("OOM", "BSR_OVF"):
            st_lbl = kv["status"]
            results[kname] = {
                "kernel_status": st_lbl,
                "convert_ms": float("nan"),
                "spmm_median_ms": float("nan"),
                "spmm_mean_ms": float("nan"),
                "gflops": float("nan"),
                "nnzb": int(kv.get("nnzb", 0)),
                "block_density": float(kv.get("block_density", "nan")),
                "fill_in": float(kv.get("fill_in", "nan")),
                "format_mem_mb": float(kv.get("format_mem_mb", "nan")),
                "notes": "BSR exceeded cuSPARSE int32 or GPU memory budget",
            }
        else:
            results[kname] = {
                "kernel_status": "OK",
                "convert_ms": float(kv.get("convert_ms", "nan")),
                "spmm_median_ms": float(kv.get("spmm_median_ms", "nan")),
                "spmm_mean_ms": float(kv.get("spmm_mean_ms", "nan")),
                "gflops": float(kv.get("gflops", "nan")),
                "nnzb": int(kv.get("nnzb", 0)),
                "block_density": float(kv.get("block_density", "nan")),
                "fill_in": float(kv.get("fill_in", "nan")),
                "format_mem_mb": float(kv.get("format_mem_mb", "nan")),
                "notes": "",
            }

    if not results:
        note = err.strip().splitlines()[-1][:140] if err.strip() else f"rc={rc}"
        for kname in CUSPARSE_KERNELS:
            results[kname] = {
                "kernel_status": status if status != "OK" else "ERR",
                "convert_ms": float("nan"),
                "spmm_median_ms": float("nan"),
                "spmm_mean_ms": float("nan"),
                "gflops": float("nan"),
                "nnzb": 0,
                "block_density": float("nan"),
                "fill_in": float("nan"),
                "format_mem_mb": float("nan"),
                "notes": note,
            }
    return results


def run_external_kernel(
    kernel: str,
    input_mtx: Path,
    perm_path: Path | None,
    perm_type: str,
    nnz: int,
    n_cols: int,
    n_iters: int,
    timeout: int,
    env: dict[str, str],
) -> dict[str, object]:
    """Run one external GPU SpMM operator from operators/ and parse its timers."""
    py = sys.executable
    perm_args = ["--perm", str(perm_path), "--perm-type", perm_type] if perm_path is not None else []

    if kernel == "flashsparse_8x8":
        cmd = [
            py, str(OPS_DIR / "flashsparse_spmm.py"), str(input_mtx),
            "--mode", "8_1", "--n-cols", str(n_cols), "--n-iterations", str(n_iters),
        ] + perm_args
    elif kernel == "flashsparse_16x8":
        cmd = [
            py, str(OPS_DIR / "flashsparse_spmm.py"), str(input_mtx),
            "--mode", "16_1", "--n-cols", str(n_cols), "--n-iterations", str(n_iters),
        ] + perm_args
    elif kernel == "dtc_spmm":
        cmd = [
            py, str(OPS_DIR / "dtc_spmm.py"), str(input_mtx),
            "--n-cols", str(n_cols), "--n-iterations", "1",
        ] + perm_args
    elif kernel == "accspmm":
        cmd = [
            py, str(OPS_DIR / "accspmm_spmm.py"), str(input_mtx),
            "--n-cols", str(n_cols),
        ] + perm_args
    elif kernel == "aspt":
        cmd = [
            py, str(OPS_DIR / "aspt_spmm.py"), str(input_mtx),
            "--n-cols", str(n_cols),
        ] + perm_args
    else:
        raise ValueError(f"Unknown external kernel: {kernel}")

    status, rc, out, err = run_cmd(cmd, timeout=timeout, env=env)
    combined = out + "\n" + err
    timers, _ = parse_timers_and_metrics(combined)
    op_ms = timers.get("operation", float("nan"))
    prep_ms = timers.get("preprocessing", 0.0)

    # Check if operator printed GPU Preprocess time directly (FlashSparse/DTC)
    m_gpu_prep = re.search(r"GPU Preprocess time:\s*([0-9eE.+\-]+)\s*seconds", combined)
    if m_gpu_prep:
        prep_ms = float(m_gpu_prep.group(1)) * 1000.0

    # Parse TC_Blocks if DTC-SpMM printed it
    nnzb = 0
    density = float("nan")
    fill_in = float("nan")
    m_tc = re.search(r"TC_Blocks:\s*(\d+)", combined)
    if m_tc:
        nnzb = int(m_tc.group(1))
        if nnzb > 0:
            slots = nnzb * 16.0 * 8.0
            density = nnz / slots
            fill_in = slots / max(1, nnz)

    if status == "OK" and (math.isnan(op_ms) or op_ms <= 0.0):
        status = "ERR"

    gflops = (2.0 * nnz * n_cols) / (op_ms * 1e6) if (status == "OK" and op_ms > 0.0) else float("nan")
    note = ""
    if status != "OK":
        lines = [ln.strip() for ln in (err + "\n" + out).splitlines() if ln.strip()]
        note = lines[-1][:140] if lines else f"rc={rc}"

    return {
        "kernel_status": status,
        "convert_ms": prep_ms if status == "OK" else float("nan"),
        "spmm_median_ms": op_ms if status == "OK" else float("nan"),
        "spmm_mean_ms": op_ms if status == "OK" else float("nan"),
        "gflops": gflops,
        "nnzb": nnzb,
        "block_density": density,
        "fill_in": fill_in,
        "format_mem_mb": float("nan"),
        "notes": note,
    }


def fmt_float(v: object) -> str:
    if v is None or v == "":
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, (int,)):
        return str(v)
    fv = float(v)
    if math.isnan(fv):
        return ""
    if math.isinf(fv):
        return "inf"
    return f"{fv:.6f}"


def parse_float(s: str) -> float:
    if s is None or s == "":
        return float("nan")
    if s == "inf":
        return float("inf")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def recompute_derived_metrics(rows: list[dict[str, str]]) -> None:
    """Populate speedup and amortization break-even columns across all rows."""
    orig_by_mk: dict[tuple[str, int, str], float] = {}
    for r in rows:
        if r.get("method") == "Original" and r.get("kernel_status") == "OK":
            t_ms = parse_float(r.get("spmm_median_ms", ""))
            if not math.isnan(t_ms) and t_ms > 0:
                key = (r["matrix"], int(r["n_cols"]), r["kernel"])
                orig_by_mk[key] = t_ms

    for r in rows:
        if r.get("kernel_status") != "OK":
            for col in (
                "speedup_vs_orig_same",
                "speedup_vs_orig_csr_prec",
                "speedup_vs_orig_csr32",
                "breakeven_iters_same",
                "breakeven_iters_vs_csr_prec",
                "breakeven_iters_vs_csr32",
            ):
                r[col] = ""
            continue

        mat = r["matrix"]
        nc = int(r["n_cols"])
        kern = r["kernel"]
        prec = r.get("precision", KERNEL_PRECISION.get(kern, "fp32"))
        t_k = parse_float(r.get("spmm_median_ms", ""))
        t_reord = parse_float(r.get("reorder_ms", "0"))
        if math.isnan(t_reord):
            t_reord = 0.0
        t_conv = parse_float(r.get("convert_ms", "0"))
        if math.isnan(t_conv):
            t_conv = 0.0

        t_orig_same = orig_by_mk.get((mat, nc, kern), float("nan"))
        t_orig_csr32 = orig_by_mk.get((mat, nc, "cusparse_csr_fp32"), float("nan"))
        csr_prec_kern = "cusparse_csr_fp16" if prec == "fp16" else "cusparse_csr_fp32"
        t_orig_csr_prec = orig_by_mk.get((mat, nc, csr_prec_kern), t_orig_csr32)

        def calc_speedup(t_base: float) -> str:
            if math.isnan(t_base) or math.isnan(t_k) or t_k <= 0:
                return ""
            return f"{t_base / t_k:.6f}"

        def calc_breakeven(t_base: float, overhead_ms: float, is_orig_same: bool = False) -> str:
            if is_orig_same and r.get("method") == "Original":
                return "0"
            if math.isnan(t_base) or math.isnan(t_k) or t_k <= 0:
                return ""
            saving = t_base - t_k
            if saving <= 1e-9:
                return "inf"
            if overhead_ms <= 0.0:
                return "1"
            return str(int(math.ceil(overhead_ms / saving)))

        r["speedup_vs_orig_same"] = calc_speedup(t_orig_same)
        r["speedup_vs_orig_csr_prec"] = calc_speedup(t_orig_csr_prec)
        r["speedup_vs_orig_csr32"] = calc_speedup(t_orig_csr32)
        r["breakeven_iters_same"] = calc_breakeven(t_orig_same, t_reord, is_orig_same=True)
        r["breakeven_iters_vs_csr_prec"] = calc_breakeven(t_orig_csr_prec, t_reord + t_conv)
        r["breakeven_iters_vs_csr32"] = calc_breakeven(t_orig_csr32, t_reord + t_conv)


def load_existing_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path: Path, rows: list[dict[str, str]]) -> None:
    recompute_derived_metrics(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    tmp.replace(path)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="GPU SpMM/BSR Speedup & Amortization Benchmark")
    ap.add_argument("--matrices", type=str, default=",".join(DEFAULT_MATRICES),
                    help="Comma-separated matrix names or paths")
    ap.add_argument("--matrices-file", type=str, default="",
                    help="Optional text file with one matrix path/name per line (overrides --matrices)")
    ap.add_argument("--shard", type=str, default="",
                    help="Optional shard spec 'idx/total' (e.g. '0/4') for striped multi-GPU runs")
    ap.add_argument("--matrix-roots", type=str, default="/data/matrices",
                    help="Comma-separated root directories to search for matrices")
    ap.add_argument("--methods", type=str, default="all",
                    help=f"Comma-separated methods or 'all' ({','.join(ALL_METHODS)})")
    ap.add_argument("--kernels", type=str, default="all",
                    help=f"Comma-separated kernels or 'all' ({','.join(ALL_KERNELS)})")
    ap.add_argument("--n-cols-list", type=str, default="256",
                    help="Comma-separated dense B column counts (default: 256)")
    ap.add_argument("--threads", type=int, default=64,
                    help="CPU threads for parallel reorderers (HALO, Mt-KaHyPar)")
    ap.add_argument("--gpu", type=int, default=None,
                    help="Optional GPU index (sets CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--warmup", type=int, default=5,
                    help="Warmup iterations for cuSPARSE benchmark")
    ap.add_argument("--iters", type=int, default=20,
                    help="Timed iterations for cuSPARSE / FlashSparse benchmarks")
    ap.add_argument("--reorder-timeout", type=int, default=600,
                    help="Per-reorderer wall-clock timeout in seconds")
    ap.add_argument("--kernel-timeout", type=int, default=300,
                    help="Per-GPU-kernel wall-clock timeout in seconds")
    ap.add_argument("--scramble", action=argparse.BooleanOptionalAction, default=True,
                    help="Deterministically scramble input matrices (default: True)")
    ap.add_argument("--seed", type=int, default=42,
                    help="Scramble PRNG seed (default: 42)")
    ap.add_argument("--resume", action="store_true",
                    help="Skip already-recorded (matrix, method, kernel, n_cols) rows")
    ap.add_argument("--retry-err", action="store_true",
                    help="With --resume, retry rows whose status was ERR")
    ap.add_argument("--out-csv", type=str, default="",
                    help="Single output CSV path (mutually exclusive with --out-dir)")
    ap.add_argument("--out-dir", type=str, default="",
                    help="Directory to write one CSV per matrix ({matrix}.csv)")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if not args.out_csv and not args.out_dir:
        print("ERROR: specify either --out-csv or --out-dir", file=sys.stderr)
        return 1

    matrix_roots = [Path(r.strip()) for r in args.matrix_roots.split(",") if r.strip()]
    if args.matrices_file:
        mf = Path(args.matrices_file)
        matrix_specs = [
            ln.strip() for ln in mf.read_text().splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
    else:
        matrix_specs = [m.strip() for m in args.matrices.split(",") if m.strip()]

    if args.shard:
        s_idx_str, s_tot_str = args.shard.split("/", 1)
        s_idx, s_tot = int(s_idx_str), int(s_tot_str)
        matrix_specs = [m for i, m in enumerate(matrix_specs) if (i % s_tot) == s_idx]
        print(f"[shard] Running shard {s_idx}/{s_tot}: {len(matrix_specs)} matrices", flush=True)

    n_cols_list = [int(x.strip()) for x in args.n_cols_list.split(",") if x.strip()]

    if args.kernels.strip().lower() == "all":
        selected_kernels = list(ALL_KERNELS)
    elif args.kernels.strip().lower() == "cusparse":
        selected_kernels = list(CUSPARSE_KERNELS)
    else:
        selected_kernels = [k.strip() for k in args.kernels.split(",") if k.strip()]

    selected_cusparse = [k for k in selected_kernels if k in CUSPARSE_KERNELS]
    selected_ext = [k for k in selected_kernels if k in EXT_KERNELS]

    per_matrix_mode = bool(args.out_dir)
    out_csv = Path(args.out_csv) if args.out_csv else Path(args.out_dir) / "_unused.csv"
    rows = load_existing_csv(out_csv) if (not per_matrix_mode and args.resume) else []

    def is_done(mat: str, method: str, kernel: str, nc: int) -> bool:
        for r in rows:
            if (
                r.get("matrix") == mat
                and r.get("method") == method
                and r.get("kernel") == kernel
                and str(r.get("n_cols")) == str(nc)
            ):
                if args.retry_err and (r.get("kernel_status") == "ERR" or r.get("reorder_status") == "ERR"):
                    return False
                return True
        return False

    def upsert_row(new_row: dict[str, str]) -> None:
        key = (new_row["matrix"], new_row["method"], new_row["kernel"], new_row["n_cols"])
        for i, r in enumerate(rows):
            if (r.get("matrix"), r.get("method"), r.get("kernel"), r.get("n_cols")) == key:
                rows[i] = new_row
                return
        rows.append(new_row)

    gpu_env = build_gpu_env(args.gpu)

    for spec in matrix_specs:
        raw_mtx = resolve_matrix_path(spec, matrix_roots)
        mat_name = raw_mtx.stem
        if per_matrix_mode:
            out_csv = Path(args.out_dir) / f"{mat_name}.csv"
            rows = load_existing_csv(out_csv) if args.resume else []
        print(f"\n==================== Matrix: {mat_name} ====================", flush=True)

        work_dir = Path(tempfile.mkdtemp(prefix=f"halo_spmm_{mat_name}_", dir="/tmp"))
        try:
            input_mtx, nrows, ncols, nnz = prepare_matrix(
                raw_mtx, work_dir, scramble=args.scramble, seed=args.seed
            )
            is_rect = (nrows != ncols)
            perm_type = "ASYMMETRIC" if is_rect else "SYMMETRIC"
            print(f"[prep] {mat_name}: {nrows}x{ncols}, nnz={nnz:,}, perm_type={perm_type}", flush=True)

            if args.methods.strip().lower() == "all":
                methods = list(RECTANGULAR_METHODS if is_rect else ALL_METHODS)
            else:
                methods = [m.strip() for m in args.methods.split(",") if m.strip()]
                if is_rect:
                    methods = [m for m in methods if m not in ("RCM", "Rabbit", "METIS-k64", "METIS-utop")]

            for method in methods:
                # Check if all (kernel, n_cols) for this (mat, method) are already done
                needed_pairs = [
                    (k, nc)
                    for nc in n_cols_list
                    for k in selected_kernels
                    if not (args.resume and is_done(mat_name, method, k, nc))
                ]
                if not needed_pairs:
                    print(f"  [skip] {method}: all kernels already in {out_csv}", flush=True)
                    continue

                print(f"  [reorder] {method} (threads={args.threads})...", flush=True)
                t0 = time.perf_counter()
                reord = run_reorderer(
                    method=method,
                    input_mtx=input_mtx,
                    rows=nrows,
                    cols=ncols,
                    nnz=nnz,
                    threads=args.threads,
                    work_dir=work_dir,
                    timeout=args.reorder_timeout,
                )
                wall_s = time.perf_counter() - t0
                print(
                    f"    -> status={reord['status']} reorder_ms={fmt_float(reord['reorder_ms'])} "
                    f"(wall={wall_s:.1f}s)",
                    flush=True,
                )

                if reord["status"] != "OK":
                    for k, nc in needed_pairs:
                        upsert_row({
                            "matrix": mat_name,
                            "scrambled": "1" if args.scramble else "0",
                            "scramble_seed": str(args.seed),
                            "rows": str(nrows),
                            "cols": str(ncols),
                            "nnz": str(nnz),
                            "perm_type": perm_type,
                            "method": method,
                            "threads": str(reord["threads"]),
                            "k": str(reord["k"]),
                            "reorder_status": str(reord["status"]),
                            "reorder_ms": fmt_float(reord["reorder_ms"]),
                            "reorder_total_inmem_ms": fmt_float(reord["total_inmem_ms"]),
                            "kernel": k,
                            "precision": KERNEL_PRECISION.get(k, "fp32"),
                            "block_size": str(KERNEL_BLOCKSIZE.get(k, 1)),
                            "n_cols": str(nc),
                            "kernel_status": str(reord["status"]),
                            "convert_ms": "",
                            "spmm_median_ms": "",
                            "spmm_mean_ms": "",
                            "gflops": "",
                            "nnzb": "",
                            "block_density": "",
                            "fill_in": "",
                            "format_mem_mb": "",
                            "notes": str(reord["notes"]),
                        })
                    save_csv(out_csv, rows)
                    continue

                perm_path = reord["perm_path"]
                for nc in n_cols_list:
                    # 1. Native cuSPARSE CSR + BSR suite (single fast C++ invocation)
                    need_cusp = [k for k in selected_cusparse if not (args.resume and is_done(mat_name, method, k, nc))]
                    if need_cusp:
                        print(f"    [gpu] cuSPARSE suite (n_cols={nc})...", flush=True)
                        cusp_res = run_cusparse_suite(
                            input_mtx=input_mtx,
                            perm_path=perm_path,
                            perm_type=perm_type,
                            n_cols=nc,
                            warmup=args.warmup,
                            iters=args.iters,
                            timeout=args.kernel_timeout,
                            env=gpu_env,
                        )
                        for k in need_cusp:
                            kr = cusp_res.get(k)
                            if kr is None:
                                continue
                            print(
                                f"      {k:20s}: status={kr['kernel_status']} "
                                f"conv={fmt_float(kr['convert_ms'])}ms "
                                f"spmm={fmt_float(kr['spmm_median_ms'])}ms "
                                f"dens={fmt_float(kr['block_density'])}",
                                flush=True,
                            )
                            upsert_row({
                                "matrix": mat_name,
                                "scrambled": "1" if args.scramble else "0",
                                "scramble_seed": str(args.seed),
                                "rows": str(nrows),
                                "cols": str(ncols),
                                "nnz": str(nnz),
                                "perm_type": perm_type,
                                "method": method,
                                "threads": str(reord["threads"]),
                                "k": str(reord["k"]),
                                "reorder_status": "OK",
                                "reorder_ms": fmt_float(reord["reorder_ms"]),
                                "reorder_total_inmem_ms": fmt_float(reord["total_inmem_ms"]),
                                "kernel": k,
                                "precision": KERNEL_PRECISION[k],
                                "block_size": str(KERNEL_BLOCKSIZE[k]),
                                "n_cols": str(nc),
                                "kernel_status": str(kr["kernel_status"]),
                                "convert_ms": fmt_float(kr["convert_ms"]),
                                "spmm_median_ms": fmt_float(kr["spmm_median_ms"]),
                                "spmm_mean_ms": fmt_float(kr["spmm_mean_ms"]),
                                "gflops": fmt_float(kr["gflops"]),
                                "nnzb": str(kr["nnzb"]) if kr["nnzb"] else "",
                                "block_density": fmt_float(kr["block_density"]),
                                "fill_in": fmt_float(kr["fill_in"]),
                                "format_mem_mb": fmt_float(kr["format_mem_mb"]),
                                "notes": str(kr["notes"]),
                            })
                        save_csv(out_csv, rows)

                    # 2. External GPU SpMM kernels (FlashSparse, DTC-SpMM, AccSpMM, ASpT)
                    for k in selected_ext:
                        if args.resume and is_done(mat_name, method, k, nc):
                            continue
                        print(f"    [gpu] {k} (n_cols={nc})...", flush=True)
                        kr = run_external_kernel(
                            kernel=k,
                            input_mtx=input_mtx,
                            perm_path=perm_path,
                            perm_type=perm_type,
                            nnz=nnz,
                            n_cols=nc,
                            n_iters=min(args.iters, 10),
                            timeout=args.kernel_timeout,
                            env=gpu_env,
                        )
                        print(
                            f"      {k:20s}: status={kr['kernel_status']} "
                            f"conv={fmt_float(kr['convert_ms'])}ms "
                            f"spmm={fmt_float(kr['spmm_median_ms'])}ms "
                            f"gflops={fmt_float(kr['gflops'])}",
                            flush=True,
                        )
                        upsert_row({
                            "matrix": mat_name,
                            "scrambled": "1" if args.scramble else "0",
                            "scramble_seed": str(args.seed),
                            "rows": str(nrows),
                            "cols": str(ncols),
                            "nnz": str(nnz),
                            "perm_type": perm_type,
                            "method": method,
                            "threads": str(reord["threads"]),
                            "k": str(reord["k"]),
                            "reorder_status": "OK",
                            "reorder_ms": fmt_float(reord["reorder_ms"]),
                            "reorder_total_inmem_ms": fmt_float(reord["total_inmem_ms"]),
                            "kernel": k,
                            "precision": KERNEL_PRECISION[k],
                            "block_size": str(KERNEL_BLOCKSIZE[k]),
                            "n_cols": str(nc),
                            "kernel_status": str(kr["kernel_status"]),
                            "convert_ms": fmt_float(kr["convert_ms"]),
                            "spmm_median_ms": fmt_float(kr["spmm_median_ms"]),
                            "spmm_mean_ms": fmt_float(kr["spmm_mean_ms"]),
                            "gflops": fmt_float(kr["gflops"]),
                            "nnzb": str(kr["nnzb"]) if kr["nnzb"] else "",
                            "block_density": fmt_float(kr["block_density"]),
                            "fill_in": fmt_float(kr["fill_in"]),
                            "format_mem_mb": fmt_float(kr["format_mem_mb"]),
                            "notes": str(kr["notes"]),
                        })
                        save_csv(out_csv, rows)

                # Clean up perm file for this method immediately
                if perm_path is not None and perm_path.exists():
                    perm_path.unlink(missing_ok=True)
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    print(f"\nDone. Wrote {len(rows)} rows to {out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
