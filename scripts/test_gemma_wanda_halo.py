#!/usr/bin/env python3
"""
Rigorous ICML Falsification Experiment:
Wanda-Pruned Gemma-2-9B-IT + HALO-Block (P W Q^T) vs. Dense FP16 cuBLAS & 2:4 cuSPARSELt
========================================================================================
Tests the core hypothesis for an unstructured sparse LLM inference paper:
  1. Collects exact input activation L2 norms ||X_j||_2 on google/gemma-2-9b-it
     using real cached C4 calibration sequences (offline).
  2. Applies exact Wanda pruning (Sun et al., ICLR 2024):
       - Standard per-output-row Wanda
       - Global layer-wise Wanda (strictly friendlier to block clustering)
     across sparsities s in {0.50, 0.70, 0.80, 0.90, 0.95}.
  3. Runs HALO-Block (two-sided co-reordering P W Q^T, b=8, K=8, 64T) and verifies
     exact bijection & numerical equivalence: (P W Q^T)(Q x) == P(W x).
  4. Measures exact 8x8 and 16x16 empty-tile fractions and block densities BEFORE
     vs. AFTER HALO-Block, plus theoretical column-tile upper bound delta_max.
  5. Benchmarks actual NVIDIA H200 wall-clock latency (CUDA events, 50 timed iters)
     for decode (N=1, 16) and prefill (N=256) against:
       - Dense FP16 cuBLAS (torch.matmul)
       - 2:4 Semi-Structured FP16 Tensor Cores (cuSPARSELt, when supported)
       - Native Generic cuSPARSE CSR FP16 & BSR-8/BSR-16 FP16 (Orig vs HALO)
       - FlashSparse-8x8 FP16 TC (Orig vs HALO, on rows >= cols layers)
"""

from __future__ import annotations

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

os.environ.setdefault("HF_HOME", "/data/models/francescopio.monaco/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
HALO_BENCH = ROOT / "build" / "halo_bench"
CUSPARSE_BENCH = ROOT / "build" / "cusparse_spmm_bench"
REORDER_PY = Path.home() / "micromamba" / "envs" / "reorder_env" / "bin" / "python3"
FLASHSPARSE_PY = ROOT / "include" / "external" / "Reordering-for-blocks" / "operators" / "flashsparse_spmm.py"
C4_PARQUET = Path("/home/francescopio.monaco/prun/prun/datasets/c4/c4_train_subset.parquet")

TARGET_LAYERS = [
    "model.layers.0.mlp.up_proj",
    "model.layers.20.mlp.up_proj",
    "model.layers.20.mlp.down_proj",
    "model.layers.41.mlp.up_proj",
]

SPARSITIES = [0.50, 0.70, 0.80, 0.90, 0.95]
BATCH_SIZES = [1, 16, 256]

RE_METRIC = re.compile(r"<Metric>\[([^\]]+)\]\s+([0-9eE.+\-]+)")
RE_TIMER = re.compile(r"<Timer>\[([^\]]+)\]\s+([0-9eE.+\-]+)\s*ms")
RE_RESULT = re.compile(r"^RESULT\s+(.*)$")


def time_cuda_fn(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        _ = fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        _ = fn()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1))
    times.sort()
    return float(times[len(times) // 2])


def compute_block_stats(mask_bool: np.ndarray, b: int) -> tuple[int, int, float, float]:
    """Exact non-empty bxb blocks, total bxb blocks, empty_tile_frac, and delta_bxb."""
    m, n = mask_bool.shape
    mb = (m + b - 1) // b
    nb = (n + b - 1) // b
    pad_m = mb * b - m
    pad_n = nb * b - n
    if pad_m > 0 or pad_n > 0:
        arr = np.pad(mask_bool, ((0, pad_m), (0, pad_n)), mode="constant", constant_values=False)
    else:
        arr = mask_bool
    blocks = arr.reshape(mb, b, nb, b).any(axis=(1, 3))
    nnzb = int(blocks.sum())
    tot = mb * nb
    nnz = int(mask_bool.sum())
    empty_frac = 1.0 - (nnzb / tot) if tot > 0 else 0.0
    delta = nnz / (nnzb * b * b) if nnzb > 0 else 0.0
    return nnzb, tot, empty_frac, delta


def write_mask_mtx(mask_bool: np.ndarray, out_path: Path) -> int:
    rows, cols = np.nonzero(mask_bool)
    nnz = len(rows)
    m, n = mask_bool.shape
    with out_path.open("wb") as f:
        f.write(f"%%MatrixMarket matrix coordinate pattern general\n{m} {n} {nnz}\n".encode())
        # Fast vectorized formatting in chunks
        chunk = 500_000
        for s in range(0, nnz, chunk):
            e = min(nnz, s + chunk)
            lines = [f"{r+1} {c+1}\n" for r, c in zip(rows[s:e].tolist(), cols[s:e].tolist())]
            f.write("".join(lines).encode())
    return nnz


def run_halo_block(mtx_path: Path, work_dir: Path, threads: int = 64) -> tuple[np.ndarray, np.ndarray, float, dict[str, float]]:
    rperm_p = work_dir / "halo.rperm"
    cperm_p = work_dir / "halo.cperm"
    cmd = [
        str(HALO_BENCH), str(mtx_path),
        "--mode", "block",
        "--b", "8", "--K", "8",
        "--threads", str(threads),
        "--reps", "1",
        "--output-perm", str(rperm_p),
        "--output-col-perm", str(cperm_p),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    text = res.stdout + "\n" + res.stderr
    timers = {k: float(v) for k, v in RE_TIMER.findall(text)}
    metrics = {k: float(v) for k, v in RE_METRIC.findall(text)}
    rperm = np.fromstring(rperm_p.read_text().strip(), sep=" ", dtype=np.int64) - 1
    cperm = np.fromstring(cperm_p.read_text().strip(), sep=" ", dtype=np.int64) - 1
    return rperm, cperm, timers.get("reordering", float("nan")), metrics


def run_cusparse_modes(mtx_path: Path, perm_path: Path | None, n_cols: int, gpu: int = 0) -> dict[str, float]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    # Use reorder_env libs so CUDA 13.3 runtime matches cusparse_spmm_bench
    reorder_lib = Path.home() / "micromamba" / "envs" / "reorder_env" / "lib"
    reorder_tgt = Path.home() / "micromamba" / "envs" / "reorder_env" / "targets" / "x86_64-linux" / "lib"
    extra = [str(p) for p in (reorder_lib, reorder_tgt) if p.is_dir()]
    if extra:
        env["LD_LIBRARY_PATH"] = ":".join(extra + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))

    out_map: dict[str, float] = {}
    for mode, bsz in [("csr_fp16", 1), ("bsr_fp16", 8), ("bsr_fp16", 16)]:
        cmd = [
            str(CUSPARSE_BENCH), str(mtx_path),
            "--mode", mode, "--blocksize", str(bsz),
            "--n-cols", str(n_cols), "--warmup", "10", "--iters", "30",
        ]
        if perm_path is not None:
            cmd += ["--perm", str(perm_path), "--perm-type", "ASYMMETRIC"]
        res = subprocess.run(cmd, capture_output=True, text=True, env=env)
        for line in res.stdout.splitlines():
            m = RE_RESULT.match(line.strip())
            if not m:
                continue
            kv = dict(tok.split("=", 1) for tok in m.group(1).split() if "=" in tok)
            if kv.get("status") in ("OOM", "BSR_OVF"):
                out_map[kv["kernel"]] = float("nan")
            elif "spmm_median_ms" in kv:
                out_map[kv["kernel"]] = float(kv["spmm_median_ms"])
    return out_map


def run_flashsparse_8x8(mtx_path: Path, perm_path: Path | None, n_cols: int, gpu: int = 0) -> float:
    if not REORDER_PY.is_file() or not FLASHSPARSE_PY.is_file():
        return float("nan")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    cmd = [
        str(REORDER_PY), str(FLASHSPARSE_PY), str(mtx_path),
        "--mode", "8_1", "--n-cols", str(n_cols), "--n-iterations", "20",
    ]
    if perm_path is not None:
        cmd += ["--perm", str(perm_path), "--perm-type", "ASYMMETRIC"]
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if res.returncode != 0:
        return float("nan")
    timers = {k: float(v) for k, v in RE_TIMER.findall(res.stdout + "\n" + res.stderr)}
    return timers.get("operation", float("nan"))


def benchmark_2_4_cusparselt(W_fp16: torch.Tensor, X_fp16: torch.Tensor) -> float:
    """Benchmark NVIDIA 2:4 semi-structured FP16 Tensor Cores (cuSPARSELt via PyTorch)."""
    try:
        from torch.sparse import to_sparse_semi_structured
        # Create valid 2:4 mask (keep top-2 of every 4 contiguous elements) for hardware latency baseline
        m, k = W_fp16.shape
        W_24 = W_fp16.clone().view(m, k // 4, 4)
        _, top2 = torch.topk(W_24.abs(), k=2, dim=-1)
        mask_24 = torch.zeros_like(W_24, dtype=torch.bool)
        mask_24.scatter_(-1, top2, True)
        W_pruned = (W_24 * mask_24).view(m, k).contiguous()
        W_semi = to_sparse_semi_structured(W_pruned)
        return time_cuda_fn(lambda: torch.mm(W_semi, X_fp16), warmup=10, iters=50)
    except Exception:
        return float("nan")


def main() -> int:
    device = torch.device("cuda:0")
    model_id = "google/gemma-2-9b-it"
    print(f"[1/4] Loading {model_id} offline from {os.environ['HF_HOME']}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
    )
    model.eval()

    print(f"[2/4] Collecting exact Wanda input activation norms ||X_j||_2 on 32 C4 sequences (len=512)...", flush=True)
    ds = load_dataset("parquet", data_files=str(C4_PARQUET), split="train")
    calib_inputs = []
    for item in ds:
        txt = item.get("text", "")
        if len(txt) < 400:
            continue
        enc = tokenizer(txt, truncation=True, max_length=512, return_tensors="pt")
        if enc["input_ids"].shape[1] >= 256:
            calib_inputs.append(enc["input_ids"])
        if len(calib_inputs) >= 32:
            break
    print(f"      Collected {len(calib_inputs)} C4 calibration sequences.", flush=True)

    # Register forward pre-hooks on target Linear layers
    named_mods = dict(model.named_modules())
    act_sq_sum: dict[str, torch.Tensor] = {}
    hooks = []

    def make_hook(lname: str):
        def _hook(_mod, inp):
            x = inp[0].detach().float()
            x2d = x.reshape(-1, x.shape[-1])
            sq = (x2d * x2d).sum(dim=0)
            if lname not in act_sq_sum:
                act_sq_sum[lname] = sq
            else:
                act_sq_sum[lname] += sq
        return _hook

    for lname in TARGET_LAYERS:
        hooks.append(named_mods[lname].register_forward_pre_hook(make_hook(lname)))

    with torch.no_grad():
        for ids in calib_inputs:
            model(ids.to(device))

    for h in hooks:
        h.remove()

    # Extract target layer weights (CPU float32) & activation L2 norms, then free the 18GB LLM from VRAM!
    layer_data = {}
    for lname in TARGET_LAYERS:
        W = named_mods[lname].weight.detach().float().cpu()
        s_col = torch.sqrt(act_sq_sum[lname].cpu().clamp_min(1e-12))
        layer_data[lname] = (W, s_col)
    del model
    torch.cuda.empty_cache()
    print("[3/4] Freed model from GPU; running Wanda + HALO-Block structural & H200 kernel benchmarks...", flush=True)

    out_rows = []
    work_dir = Path(tempfile.mkdtemp(prefix="gemma_wanda_halo_", dir="/tmp"))
    try:
        # First measure dense cuBLAS FP16 & 2:4 cuSPARSELt per unique shape across batch sizes
        dense_cache: dict[tuple[int, int, int], tuple[float, float]] = {}
        for lname, (W_cpu, _) in layer_data.items():
            m, k = W_cpu.shape
            for n_cols in BATCH_SIZES:
                if (m, k, n_cols) in dense_cache:
                    continue
                W_gpu = W_cpu.to(device=device, dtype=torch.float16).contiguous()
                X_gpu = torch.randn((k, n_cols), device=device, dtype=torch.float16)
                t_dense = time_cuda_fn(lambda: torch.mm(W_gpu, X_gpu), warmup=20, iters=50)
                t_24 = benchmark_2_4_cusparselt(W_gpu, X_gpu) if n_cols >= 16 else float("nan")
                dense_cache[(m, k, n_cols)] = (t_dense, t_24)
                del W_gpu, X_gpu
                torch.cuda.empty_cache()

        print("\n=== DENSE FP16 cuBLAS & 2:4 cuSPARSELt BASELINES ON H200 ===")
        for (m, k, nc), (td, t24) in sorted(dense_cache.items()):
            print(f"  Shape {m:5d}x{k:<5d} x {nc:3d}: Dense cuBLAS FP16 = {td:.4f} ms | 2:4 cuSPARSELt FP16 = {t24:.4f} ms", flush=True)

        # Evaluate each layer x wanda_mode x sparsity
        for lname in TARGET_LAYERS:
            W_cpu, s_col = layer_data[lname]
            m, k = W_cpu.shape
            metric = W_cpu.abs() * s_col.unsqueeze(0)

            # Focus on middle layer 20 for full sweep (row + global) and layers 0 & 41 for row Wanda
            modes = ["row_wanda", "global_wanda"] if "layers.20." in lname else ["row_wanda"]
            for wmode in modes:
                for sp in SPARSITIES:
                    if wmode == "row_wanda":
                        k_prune = int(round(sp * k))
                        thresh = torch.kthvalue(metric, k_prune, dim=1, keepdim=True).values
                        mask = (metric > thresh).numpy()
                    else:
                        # Global layer-wise Wanda threshold
                        flat = metric.view(-1)
                        k_prune = int(round(sp * flat.numel()))
                        thresh = torch.kthvalue(flat, k_prune).values
                        mask = (metric > thresh).numpy()

                    true_sp = 1.0 - (mask.sum() / mask.size)
                    nnzb8_o, tot8, emp8_o, d8_o = compute_block_stats(mask, 8)
                    nnzb16_o, tot16, emp16_o, d16_o = compute_block_stats(mask, 16)

                    mtx_p = work_dir / "w.mtx"
                    write_mask_mtx(mask, mtx_p)
                    rperm, cperm, reord_ms, hmet = run_halo_block(mtx_p, work_dir, threads=64)

                    # Verify exact numerical equivalence: (P W Q^T)(Q x) == P(W x)
                    W_sp = (W_cpu.numpy() * mask).astype(np.float32)
                    x_vec = np.random.default_rng(0).standard_normal((k, 4), dtype=np.float32)
                    y_ref = (W_sp @ x_vec)[rperm, :]
                    W_perm = W_sp[rperm, :][:, cperm]
                    y_perm = W_perm @ x_vec[cperm, :]
                    max_err = float(np.max(np.abs(y_ref - y_perm)))
                    assert max_err < 1e-3, f"Numerical mismatch! max_err={max_err}"

                    mask_h = mask[rperm, :][:, cperm]
                    nnzb8_h, _, emp8_h, d8_h = compute_block_stats(mask_h, 8)
                    nnzb16_h, _, emp16_h, d16_h = compute_block_stats(mask_h, 16)
                    red8 = nnzb8_o / max(1, nnzb8_h)
                    d8_max = hmet.get("delta_max", float("nan"))

                    # Save two-sided 1-based perm file for GPU kernels
                    perm_p = work_dir / "halo.perm"
                    perm_p.write_text(
                        " ".join(str(int(v) + 1) for v in rperm) + "\n"
                        + " ".join(str(int(v) + 1) for v in cperm) + "\n"
                    )

                    # Benchmark H200 GPU kernels on representative layer 20 up_proj & down_proj at s in {0.50, 0.80, 0.90, 0.95}
                    gpu_bench = ("layers.20." in lname and sp in (0.50, 0.80, 0.90, 0.95))
                    for nc in (BATCH_SIZES if gpu_bench else [256]):
                        t_dense, t_24 = dense_cache[(m, k, nc)]
                        csr_o = bsr8_o = bsr16_o = fs8_o = float("nan")
                        csr_h = bsr8_h = bsr16_h = fs8_h = float("nan")
                        if gpu_bench:
                            mo = run_cusparse_modes(mtx_p, None, nc, gpu=0)
                            mh = run_cusparse_modes(mtx_p, perm_p, nc, gpu=0)
                            csr_o, bsr8_o, bsr16_o = mo.get("cusparse_csr_fp16", float("nan")), mo.get("cusparse_bsr8_fp16", float("nan")), mo.get("cusparse_bsr16_fp16", float("nan"))
                            csr_h, bsr8_h, bsr16_h = mh.get("cusparse_csr_fp16", float("nan")), mh.get("cusparse_bsr8_fp16", float("nan")), mh.get("cusparse_bsr16_fp16", float("nan"))
                            if m >= k and nc >= 16:
                                fs8_o = run_flashsparse_8x8(mtx_p, None, nc, gpu=0)
                                fs8_h = run_flashsparse_8x8(mtx_p, perm_p, nc, gpu=0)

                        row = {
                            "layer": lname,
                            "shape": f"{m}x{k}",
                            "wanda_mode": wmode,
                            "target_sparsity": f"{sp:.2f}",
                            "true_sparsity": f"{true_sp:.4f}",
                            "n_cols": nc,
                            "halo_ms": f"{reord_ms:.1f}",
                            "max_num_err": f"{max_err:.2e}",
                            "empty8_orig": f"{100*emp8_o:.2f}%",
                            "empty8_halo": f"{100*emp8_h:.2f}%",
                            "delta8_orig": f"{d8_o:.4f}",
                            "delta8_halo": f"{d8_h:.4f}",
                            "delta8_max": f"{d8_max:.4f}",
                            "blk8_red": f"{red8:.2f}x",
                            "empty16_orig": f"{100*emp16_o:.2f}%",
                            "empty16_halo": f"{100*emp16_h:.2f}%",
                            "dense_cublas_ms": f"{t_dense:.4f}",
                            "semi24_ms": f"{t_24:.4f}" if not math.isnan(t_24) else "--",
                            "csr16_orig_ms": f"{csr_o:.4f}" if not math.isnan(csr_o) else "--",
                            "csr16_halo_ms": f"{csr_h:.4f}" if not math.isnan(csr_h) else "--",
                            "bsr8_orig_ms": f"{bsr8_o:.4f}" if not math.isnan(bsr8_o) else "--",
                            "bsr8_halo_ms": f"{bsr8_h:.4f}" if not math.isnan(bsr8_h) else "--",
                            "bsr16_halo_ms": f"{bsr16_h:.4f}" if not math.isnan(bsr16_h) else "--",
                            "fs8_orig_ms": f"{fs8_o:.4f}" if not math.isnan(fs8_o) else "--",
                            "fs8_halo_ms": f"{fs8_h:.4f}" if not math.isnan(fs8_h) else "--",
                        }
                        out_rows.append(row)
                        if nc == 256 or gpu_bench:
                            print(
                                f"  {lname.split('layers.')[1]:16s} {wmode:12s} s={sp:.2f} N={nc:3d} | "
                                f"empty8: {100*emp8_o:5.1f}%->{100*emp8_h:5.1f}% (d8:{d8_o:.3f}->{d8_h:.3f}, max={d8_max:.3f}, {red8:.2f}x) | "
                                f"empty16: {100*emp16_o:5.1f}%->{100*emp16_h:5.1f}% | "
                                f"Dense={t_dense:.3f}ms BSR8h={row['bsr8_halo_ms']}ms FS8h={row['fs8_halo_ms']}ms CSR16h={row['csr16_halo_ms']}ms",
                                flush=True,
                            )
                    mtx_p.unlink(missing_ok=True)
                    perm_p.unlink(missing_ok=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    out_csv = ROOT / "results" / "gemma_wanda_halo_falsification.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\n[4/4] Done! Wrote {len(out_rows)} rows to {out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
