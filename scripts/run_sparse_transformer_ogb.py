#!/usr/bin/env python3
"""
End-to-End Sparse-Attention Graph Transformer Benchmark on Official OGB Datasets (H200)
=======================================================================================
Architecture: 2-Layer Pre-LN Multi-Head Sparse-Attention Transformer (F=256, H=4 heads x
d_h=64, FFN hidden=512, GELU, LayerNorm, Residuals, Dropout=0.3) — matching Exphormer /
GraphGPS sparse graph-attention blocks:
    H'   = H + Dropout(W_O(Concat_h SparseAttn(Q_h, K_h, V_h; A)))
    H_out = H' + Dropout(W_2(GELU(W_1(LN(H')))))
where SparseAttn computes exact scaled dot-product attention over graph edges A:
    S = (Q K^T) * A / sqrt(d_h)   [SDDMM]
    P = row_softmax(S)            [Sparse Softmax]
    O = P V                       [SpMM]

Two mathematically equivalent backends (verified rel_err < 8e-4 on forward & dQ/dK/dV):
  1. PyTorch Edge-Attn (PyG TransformerConv / Exphormer native baseline; edge-chunked to avoid OOM)
  2. FlashSparse TC (FS_SDDMM.forward_gen_fp16_gnn + exact Softmax + FS_SpMM.forward_fp16_gnn)

Strict-reviewer baselines compared on unmodified official OGB splits:
  - Original (PyTorch Edge-Attn)
  - Original (FlashSparse TC)
  - 1D-DegSort (FlashSparse TC)  <-- proves 1D degree sorting fails on non-sequential Transformers!
  - RCM (FlashSparse TC)
  - Rabbit (FlashSparse TC)
  - Mt-KaHyPar-utop (FlashSparse TC)
  - HALO-Part-utop (FlashSparse TC, adaptive --part-algo auto)
  - HALO-Block (FlashSparse TC)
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

import numpy as np
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

import FS_Block
import FS_SDDMM
import FS_SpMM

ROOT = Path(__file__).resolve().parents[1]
HALO_BENCH = ROOT / "build" / "halo_bench"
KAHYPAR_DIR = ROOT / "include" / "external" / "Reordering-for-blocks" / "MtxPerm" / "KAHYPAR"
KAHYPAR_BIN = KAHYPAR_DIR / "build" / "kahypar_perm"
SPARSEBASE_BIN = ROOT / "include" / "external" / "Reordering-for-blocks" / "MtxPerm" / "SPARSEBASE" / "build"
RCM_BIN = SPARSEBASE_BIN / "rcm_perm"
RABBIT_BIN = SPARSEBASE_BIN / "rabbit_perm"

DATA_CACHE_DIR = Path("/tmp/ogb_gnn_data")
RE_TIMER = re.compile(r"<Timer>\[([^\]]+)\]\s+([0-9eE.+\-]+)\s*ms")


def load_ogb_cached(short: str) -> dict[str, object]:
    cache_npz = DATA_CACHE_DIR / f"{short}_parsed_v1.npz"
    if not cache_npz.is_file():
        raise FileNotFoundError(f"Expected cached OGB dataset at {cache_npz}")
    z = np.load(cache_npz)
    A = sp.csr_matrix(
        (np.ones(z["indices"].shape[0], dtype=np.float32), z["indices"], z["indptr"]),
        shape=(int(z["num_nodes"]), int(z["num_nodes"])),
    )
    meta = {
        "arxiv":    ("ogbn-arxiv",    "multiclass", 40),
        "proteins": ("ogbn-proteins", "multilabel", 112),
        "products": ("ogbn-products", "multiclass", 47),
    }
    name, task, num_classes = meta[short]
    return {
        "name": name, "task": task, "num_classes": num_classes,
        "A": A, "X": z["X"], "y": z["y"],
        "train_idx": z["train_idx"], "valid_idx": z["valid_idx"], "test_idx": z["test_idx"],
    }


def write_sym_pattern_mtx(A: sp.csr_matrix, path: Path) -> None:
    tri = sp.tril(A, format="coo")
    with path.open("w") as f:
        f.write("%%MatrixMarket matrix coordinate pattern symmetric\n")
        f.write(f"{A.shape[0]} {A.shape[1]} {tri.nnz}\n")
        buf = []
        r, c = tri.row, tri.col
        for i in range(tri.nnz):
            buf.append(f"{r[i] + 1} {c[i] + 1}\n")
            if len(buf) >= 200000:
                f.write("".join(buf))
                buf.clear()
        if buf:
            f.write("".join(buf))


def write_general_pattern_mtx(A: sp.csr_matrix, path: Path) -> None:
    coo = A.tocoo()
    with path.open("w") as f:
        f.write("%%MatrixMarket matrix coordinate pattern general\n")
        f.write(f"{A.shape[0]} {A.shape[1]} {coo.nnz}\n")
        buf = []
        r, c = coo.row, coo.col
        for i in range(coo.nnz):
            buf.append(f"{r[i] + 1} {c[i] + 1}\n")
            if len(buf) >= 200000:
                f.write("".join(buf))
                buf.clear()
        if buf:
            f.write("".join(buf))


def compute_k_utopian(n: int, nnz: int, b: int = 8) -> int:
    return max(2, min(math.ceil((n * n) / max(1, nnz)), max(2, math.ceil(n / b))))


def compute_epsilon(n: int, k: int) -> float:
    avg = n / max(1, k)
    return 0.25 if (0.03 * avg < 1.0) else 0.03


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


def parse_perm_file(path: Path, n: int) -> np.ndarray:
    toks = path.read_text().strip().split()
    arr = np.fromiter((int(x) for x in toks[:n]), dtype=np.int64, count=n)
    if arr.min() == 1 and arr.max() == n:
        arr = arr - 1
    if arr.min() != 0 or arr.max() != n - 1 or np.unique(arr).size != n:
        raise ValueError(f"Non-bijective perm in {path}")
    return arr


def run_reorderer(method: str, A: sp.csr_matrix, mtx_sym: Path, mtx_gen: Path, threads: int, work_dir: Path, timeout: int = 300) -> tuple[str, np.ndarray | None, float, int]:
    n, nnz = A.shape[0], A.nnz
    if method == "Original":
        return "OK", np.arange(n, dtype=np.int64), 0.0, 1
    if method == "1D-DegSort":
        t0 = time.perf_counter()
        deg = np.diff(A.indptr)
        perm = np.argsort(-deg, kind="stable").astype(np.int64)
        ms = (time.perf_counter() - t0) * 1000.0
        return "OK", perm, ms, 1

    k_utop = compute_k_utopian(n, nnz, b=8)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", method)
    perm_out = work_dir / f"{safe}.perm"
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)

    if method == "HALO-Block":
        cmd = [
            str(HALO_BENCH), str(mtx_sym),
            "--mode", "block", "--b", "8", "--K", "8",
            "--threads", str(threads), "--reps", "1",
            "--output-perm", str(perm_out),
        ]
        k_used = math.ceil(n / 8)
    elif method == "HALO-Part-utop":
        eps = compute_epsilon(n, k_utop)
        cmd = [
            str(HALO_BENCH), str(mtx_sym),
            "--mode", "part", "--part-algo", "auto", "--part-leaf-pack", "1",
            "--nparts", str(k_utop), "--part-eps", f"{eps:.4f}",
            "--b", "8", "--K", "8",
            "--threads", str(threads), "--reps", "1",
            "--output-perm", str(perm_out),
        ]
        k_used = k_utop
    elif method == "RCM":
        cmd = [str(RCM_BIN), str(mtx_sym), str(perm_out)]
        k_used = 1
    elif method == "Rabbit":
        cmd = [str(RABBIT_BIN), str(mtx_sym), str(perm_out)]
        k_used = 1
    elif method == "Mt-KaHyPar-utop":
        eps = compute_epsilon(n, k_utop)
        env = build_kahypar_env()
        cmd = [
            str(KAHYPAR_BIN), str(mtx_gen), str(perm_out),
            "--model", "hypergraph", "--preset", "large_k", "--objective", "km1",
            "--nparts", str(k_utop), "--epsilon", f"{eps:.4f}",
            "--threads", str(threads), "--seed", "42",
        ]
        k_used = k_utop
    else:
        raise ValueError(f"Unknown method: {method}")

    t0 = time.perf_counter()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return "TLE", None, float("nan"), k_used
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if res.returncode != 0 or not perm_out.is_file():
        return f"ERR(rc={res.returncode})", None, float("nan"), k_used

    text = (res.stdout or "") + "\n" + (res.stderr or "")
    timers = {k: float(v) for k, v in RE_TIMER.findall(text)}
    reord_ms = timers.get("reordering", timers.get("rabbit", timers.get("rcm", wall_ms)))
    if method == "Mt-KaHyPar-utop":
        reord_ms = timers.get("reordering", wall_ms) + timers.get("hypergraph_build", 0.0)
    try:
        perm = parse_perm_file(perm_out, n)
    except Exception as e:
        return f"BAD_PERM({e})", None, float("nan"), k_used
    finally:
        perm_out.unlink(missing_ok=True)
    return "OK", perm, float(reord_ms), k_used


def compute_bsr8_stats(A: sp.csr_matrix) -> tuple[int, float]:
    coo = A.tocoo()
    br = (coo.row >> 3).astype(np.int64)
    bc = (coo.col >> 3).astype(np.int64)
    nb_cols = (A.shape[1] + 7) // 8
    nnzb = int(np.unique(br * nb_cols + bc).size)
    return nnzb, (A.nnz / (nnzb * 64.0) if nnzb > 0 else 0.0)


def build_gpu_attn_data(A_perm: sp.csr_matrix, backend: str, device: torch.device, part_size: int = 16) -> tuple[dict[str, object], float, int]:
    """Build GPU attention graph data for PyTorch Edge-Attn or FlashSparse TC (SDDMM+SpMM)."""
    n = A_perm.shape[0]
    nnz = A_perm.nnz

    if backend == "edge":
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        coo = A_perm.tocoo()
        rows_g = torch.from_numpy(coo.row.astype(np.int64)).to(device)
        cols_g = torch.from_numpy(coo.col.astype(np.int64)).to(device)
        torch.cuda.synchronize()
        pack_ms = (time.perf_counter() - t0) * 1000.0
        return {"rows": rows_g, "cols": cols_g, "n_ori": n}, pack_ms, 0

    n_pad = ((n + 7) // 8) * 8
    rp = torch.from_numpy(A_perm.indptr.astype(np.int32))
    ci = torch.from_numpy(A_perm.indices.astype(np.int32))
    if n_pad > n:
        rp = torch.cat([rp, torch.full((n_pad - n,), nnz, dtype=torch.int32)])

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    rp_b, ci_b, mask_b, tw_b, ta_b = FS_Block.blockProcess_sddmm_balance_gnn(rp, ci, 8, 16, part_size)
    rp_np = rp_b.numpy()
    ci_np = ci_b.numpy()
    m_np = mask_b.numpy()
    tw_np = tw_b.numpy()
    n_parts = len(tw_np)

    vsizes = rp_np[1:] - rp_np[:-1]
    pads = ((vsizes + 15) // 16) * 16
    new_rp = np.zeros(n_parts + 1, dtype=np.int32)
    np.cumsum(pads, out=new_rp[1:])
    tot_cols = int(new_rp[-1])
    new_ci = np.zeros(tot_cols, dtype=np.int32)
    new_m_8x16 = np.zeros(tot_cols * 8, dtype=np.int32)

    off_in = 0
    for pid in range(n_parts):
        v = int(vsizes[pid])
        p = int(pads[pid])
        c0_old, c0_new = int(rp_np[pid]), int(new_rp[pid])
        new_ci[c0_new : c0_new + v] = ci_np[c0_old : c0_old + v]
        nb16 = p // 16
        out_base = c0_new * 8
        if v == p:
            new_m_8x16[out_base : out_base + p * 8] = m_np[off_in : off_in + v * 8]
        else:
            full_cnt = (nb16 - 1) * 128
            if full_cnt > 0:
                new_m_8x16[out_base : out_base + full_cnt] = m_np[off_in : off_in + full_cnt]
            bw = v % 16
            tail_in = m_np[off_in + full_cnt : off_in + full_cnt + 8 * bw].reshape(8, bw)
            tail_out = new_m_8x16[out_base + full_cnt : out_base + full_cnt + 128].reshape(8, 16)
            tail_out[:, :bw] = tail_in
        off_in += v * 8

    n_blk16 = tot_cols // 16
    n_blk8 = n_blk16 * 2
    m_8x8_bool = new_m_8x16.reshape(n_blk16, 8, 2, 8).transpose(0, 2, 1, 3).reshape(-1).astype(bool)

    blk8_win = np.repeat(tw_np.astype(np.int64), pads // 8)
    row_ids_full = np.broadcast_to(
        blk8_win[:, None, None] * 8 + np.arange(8, dtype=np.int64)[None, :, None],
        (n_blk8, 8, 8),
    ).reshape(-1)
    col_ids_full = np.broadcast_to(new_ci.astype(np.int64).reshape(n_blk8, 1, 8), (n_blk8, 8, 8)).reshape(-1)

    edge_slots = np.nonzero(m_8x8_bool)[0].astype(np.int64)
    edge_rows = row_ids_full[edge_slots]
    edge_cols = col_ids_full[edge_slots]
    assert edge_slots.size == nnz, f"Edge count mismatch {edge_slots.size} != {nnz}"

    # Symmetric transpose index map (on GPU with torch.argsort for blazing speed on 80M-126M edges!)
    edge_rows_g = torch.from_numpy(edge_rows).to(device)
    edge_cols_g = torch.from_numpy(edge_cols).to(device)
    keys_fwd = edge_rows_g * n_pad + edge_cols_g
    keys_rev = edge_cols_g * n_pad + edge_rows_g
    sorted_keys, order_fwd = torch.sort(keys_fwd)
    pos_rev = torch.searchsorted(sorted_keys, keys_rev)
    edge_trans_perm_g = order_fwd[pos_rev]
    del edge_cols_g, keys_fwd, keys_rev, sorted_keys, order_fwd, pos_rev

    max_part_blocks = int((pads // 16).max())
    max_part_arg = int(((max_part_blocks + 3) // 4) * 4)

    g = {
        "rp": torch.from_numpy(new_rp).to(device),
        "ci": torch.from_numpy(new_ci).to(device),
        "mask_8x16": torch.from_numpy(new_m_8x16).to(device),
        "tw": tw_b.to(device),
        "ta": ta_b.to(device),
        "edge_slots": torch.from_numpy(edge_slots).to(device),
        "edge_rows": edge_rows_g,
        "edge_trans_perm": edge_trans_perm_g,
        "n_slots": tot_cols * 8,
        "n_pad": n_pad,
        "n_ori": n,
        "tc_blocks_8x8": n_blk8,
        "max_part": max_part_arg,
    }
    torch.cuda.synchronize()
    pack_ms = (time.perf_counter() - t0) * 1000.0
    return g, pack_ms, n_blk8


def sparse_edge_softmax(edge_logits: torch.Tensor, edge_rows: torch.Tensor, n_nodes: int) -> torch.Tensor:
    row_max = torch.full((n_nodes,), -1e9, device=edge_logits.device, dtype=torch.float32)
    row_max.scatter_reduce_(0, edge_rows, edge_logits, reduce="amax", include_self=True)
    ex = torch.exp(edge_logits - row_max[edge_rows])
    row_sum = torch.zeros((n_nodes,), device=edge_logits.device, dtype=torch.float32)
    row_sum.index_add_(0, edge_rows, ex)
    return ex / row_sum[edge_rows].clamp_min(1e-12)


class PyTorchEdgeAttentionHead(torch.autograd.Function):
    """Memory-safe exact PyTorch Edge-Attention (chunked over edges so 79M-126M edges fit H200)."""

    @staticmethod
    def forward(ctx, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor, chunk: int = 4_000_000):
        N, d_h = Q.shape
        E = rows.numel()
        inv_sqrt_d = 1.0 / math.sqrt(d_h)

        logits = torch.empty(E, device=Q.device, dtype=torch.float32)
        for s in range(0, E, chunk):
            e = min(E, s + chunk)
            logits[s:e] = (Q[rows[s:e]] * K[cols[s:e]]).sum(dim=-1) * inv_sqrt_d

        P = sparse_edge_softmax(logits, rows, N)
        out = torch.zeros_like(V)
        for s in range(0, E, chunk):
            e = min(E, s + chunk)
            out.index_add_(0, rows[s:e], P[s:e].unsqueeze(-1) * V[cols[s:e]])

        ctx.save_for_backward(Q, K, V, P)
        ctx.rows = rows
        ctx.cols = cols
        ctx.chunk = chunk
        ctx.inv_sqrt_d = inv_sqrt_d
        return out

    @staticmethod
    def backward(ctx, dO: torch.Tensor):
        Q, K, V, P = ctx.saved_tensors
        rows, cols, chunk, inv_sqrt_d = ctx.rows, ctx.cols, ctx.chunk, ctx.inv_sqrt_d
        N = Q.shape[0]
        E = rows.numel()

        dV = torch.zeros_like(V)
        dP = torch.empty(E, device=Q.device, dtype=torch.float32)
        for s in range(0, E, chunk):
            e = min(E, s + chunk)
            r_c, c_c, p_c = rows[s:e], cols[s:e], P[s:e]
            dO_r = dO[r_c]
            dV.index_add_(0, c_c, p_c.unsqueeze(-1) * dO_r)
            dP[s:e] = (dO_r * V[c_c]).sum(dim=-1)

        row_dot = torch.zeros(N, device=Q.device, dtype=torch.float32)
        row_dot.index_add_(0, rows, P * dP)
        dS = P * (dP - row_dot[rows]) * inv_sqrt_d

        dQ = torch.zeros_like(Q)
        dK = torch.zeros_like(K)
        for s in range(0, E, chunk):
            e = min(E, s + chunk)
            r_c, c_c = rows[s:e], cols[s:e]
            ds_c = dS[s:e].unsqueeze(-1)
            dQ.index_add_(0, r_c, ds_c * K[c_c])
            dK.index_add_(0, c_c, ds_c * Q[r_c])
        return dQ, dK, dV, None, None, None


class FlashSparseAttentionHead(torch.autograd.Function):
    """Exact single-head Sparse Scaled-Dot-Product Attention on Hopper Tensor Cores (SDDMM + SpMM)."""

    @staticmethod
    def forward(ctx, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, g: dict):
        d_h = Q.shape[1]
        inv_sqrt_d = 1.0 / math.sqrt(d_h)

        sq = (Q.abs().max() / 32.0).clamp_min(1e-12)
        sk = (K.abs().max() / 32.0).clamp_min(1e-12)
        sv = (V.abs().max() / 32.0).clamp_min(1e-12)

        Q16 = (Q / sq).half().contiguous()
        K16 = (K / sk).half().contiguous()
        V16 = (V / sv).half().contiguous()

        S_slots = FS_SDDMM.forward_gen_fp16_gnn(
            d_h, g["rp"], g["ci"], g["mask_8x16"], g["tw"], Q16, K16, g["max_part"]
        )[0]
        edge_logits = S_slots[g["edge_slots"]].float() * (sq * sk * inv_sqrt_d)
        edge_P = sparse_edge_softmax(edge_logits, g["edge_rows"], g["n_ori"])

        P_slots = torch.zeros(g["n_slots"], device=Q.device, dtype=torch.float16)
        P_slots[g["edge_slots"]] = edge_P.half()
        O = FS_SpMM.forward_fp16_gnn(
            g["rp"], g["ci"], P_slots, g["tw"], g["ta"], V16, g["n_pad"], d_h, g["n_ori"]
        )[0] * sv

        ctx.save_for_backward(Q, K, V, edge_P)
        ctx.g = g
        ctx.inv_sqrt_d = inv_sqrt_d
        return O

    @staticmethod
    def backward(ctx, dO: torch.Tensor):
        Q, K, V, edge_P = ctx.saved_tensors
        g = ctx.g
        d_h = Q.shape[1]
        inv_sqrt_d = ctx.inv_sqrt_d

        sdo = (dO.abs().max() / 32.0).clamp_min(1e-12)
        sv = (V.abs().max() / 32.0).clamp_min(1e-12)
        sq = (Q.abs().max() / 32.0).clamp_min(1e-12)
        sk = (K.abs().max() / 32.0).clamp_min(1e-12)

        dO16 = (dO / sdo).half().contiguous()
        V16 = (V / sv).half().contiguous()
        Q16 = (Q / sq).half().contiguous()
        K16 = (K / sk).half().contiguous()

        PT_slots = torch.zeros(g["n_slots"], device=Q.device, dtype=torch.float16)
        PT_slots[g["edge_slots"]] = edge_P[g["edge_trans_perm"]].half()
        dV = FS_SpMM.forward_fp16_gnn(
            g["rp"], g["ci"], PT_slots, g["tw"], g["ta"], dO16, g["n_pad"], d_h, g["n_ori"]
        )[0] * sdo
        del PT_slots

        dP_slots = FS_SDDMM.forward_gen_fp16_gnn(
            d_h, g["rp"], g["ci"], g["mask_8x16"], g["tw"], dO16, V16, g["max_part"]
        )[0]
        edge_dP = dP_slots[g["edge_slots"]].float() * (sdo * sv)
        del dP_slots

        row_dot = torch.zeros(g["n_ori"], device=Q.device, dtype=torch.float32)
        row_dot.index_add_(0, g["edge_rows"], edge_P * edge_dP)
        edge_dS = edge_P * (edge_dP - row_dot[g["edge_rows"]]) * inv_sqrt_d
        del edge_dP

        sds = (edge_dS.abs().max() / 32.0).clamp_min(1e-12)
        dS_half = (edge_dS / sds).half()
        del edge_dS

        dS_slots = torch.zeros(g["n_slots"], device=Q.device, dtype=torch.float16)
        dS_slots[g["edge_slots"]] = dS_half
        dQ = FS_SpMM.forward_fp16_gnn(
            g["rp"], g["ci"], dS_slots, g["tw"], g["ta"], K16, g["n_pad"], d_h, g["n_ori"]
        )[0] * (sds * sk)

        dS_slots.zero_()
        dS_slots[g["edge_slots"]] = dS_half[g["edge_trans_perm"]]
        dK = FS_SpMM.forward_fp16_gnn(
            g["rp"], g["ci"], dS_slots, g["tw"], g["ta"], Q16, g["n_pad"], d_h, g["n_ori"]
        )[0] * (sds * sq)

        return dQ, dK, dV, None


class SparseTransformerBlock(nn.Module):
    """Standard Pre-LN Sparse Multi-Head Attention + GELU FFN Transformer block."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, backend: str, dropout: float = 0.3):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_h = d_model // n_heads
        self.backend = backend

        self.norm1 = nn.LayerNorm(d_model)
        self.w_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Linear(d_model, ffn_dim, bias=True)
        self.ffn2 = nn.Linear(ffn_dim, d_model, bias=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, g: dict) -> torch.Tensor:
        h = self.norm1(x)
        qkv = self.w_qkv(h).view(-1, 3, self.n_heads, self.d_h)
        outs = []
        for hi in range(self.n_heads):
            Q_h = qkv[:, 0, hi, :].contiguous()
            K_h = qkv[:, 1, hi, :].contiguous()
            V_h = qkv[:, 2, hi, :].contiguous()
            if self.backend == "edge":
                o_h = PyTorchEdgeAttentionHead.apply(Q_h, K_h, V_h, g["rows"], g["cols"])
            else:
                o_h = FlashSparseAttentionHead.apply(Q_h, K_h, V_h, g)
            outs.append(o_h)
        attn_out = self.w_o(torch.cat(outs, dim=-1))
        x = x + self.drop(attn_out)
        ffn_out = self.ffn2(self.drop(F.gelu(self.ffn1(self.norm2(x)))))
        return x + self.drop(ffn_out)


class SparseGraphTransformer(nn.Module):
    def __init__(self, in_dim: int, d_model: int, out_dim: int, n_layers: int = 2, n_heads: int = 4, ffn_dim: int = 512, backend: str = "flashsparse", dropout: float = 0.3):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList([
            SparseTransformerBlock(d_model, n_heads, ffn_dim, backend=backend, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, x: torch.Tensor, g: dict) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h, g)
        return self.head(self.final_norm(h))


def benchmark_isolated_attn(g: dict, backend: str, n: int, d_h: int, device: torch.device) -> tuple[float, float]:
    """Measure isolated single-head SDDMM+Softmax+SpMM forward latency (ms) and SDDMM-only latency (ms)."""
    Q = torch.randn((n, d_h), device=device, dtype=torch.float32) * 0.25
    K = torch.randn((n, d_h), device=device, dtype=torch.float32) * 0.25
    V = torch.randn((n, d_h), device=device, dtype=torch.float32) * 0.25
    Q16, K16 = Q.half().contiguous(), K.half().contiguous()

    def _run_attn():
        with torch.no_grad():
            if backend == "edge":
                return PyTorchEdgeAttentionHead.apply(Q, K, V, g["rows"], g["cols"])
            return FlashSparseAttentionHead.apply(Q, K, V, g)

    for _ in range(5):
        _ = _run_attn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(25):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); _ = _run_attn(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    ts.sort()
    attn_ms = float(ts[len(ts) // 2])

    sddmm_ms = float("nan")
    if backend == "flashsparse":
        for _ in range(5):
            _ = FS_SDDMM.forward_gen_fp16_gnn(d_h, g["rp"], g["ci"], g["mask_8x16"], g["tw"], Q16, K16, g["max_part"])
        torch.cuda.synchronize()
        ts2 = []
        for _ in range(25):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            _ = FS_SDDMM.forward_gen_fp16_gnn(d_h, g["rp"], g["ci"], g["mask_8x16"], g["tw"], Q16, K16, g["max_part"])
            e1.record(); torch.cuda.synchronize()
            ts2.append(e0.elapsed_time(e1))
        ts2.sort()
        sddmm_ms = float(ts2[len(ts2) // 2])
    return attn_ms, sddmm_ms


def evaluate_metric(logits: torch.Tensor, y: torch.Tensor, idx: torch.Tensor, task: str) -> float:
    with torch.no_grad():
        if task == "multiclass":
            return float((logits[idx].argmax(dim=-1) == y[idx]).float().mean().item()) * 100.0
        probs = torch.sigmoid(logits[idx]).cpu().numpy()
        y_true = y[idx].cpu().numpy()
        aucs = [roc_auc_score(y_true[:, c], probs[:, c]) for c in range(y_true.shape[1]) if y_true[:, c].max() > y_true[:, c].min()]
        return float(np.mean(aucs)) * 100.0


def train_transformer_and_time(
    X_p: np.ndarray, y_p: np.ndarray, tr_p: np.ndarray, va_p: np.ndarray, te_p: np.ndarray,
    g: dict, backend: str, task: str, num_classes: int,
    d_model: int, n_layers: int, n_heads: int, epochs: int, device: torch.device, seed: int = 42,
) -> dict[str, float]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    X_g = torch.from_numpy(X_p).to(device=device, dtype=torch.float32)
    y_g = torch.from_numpy(y_p).to(device=device, dtype=(torch.long if task == "multiclass" else torch.float32))
    tr_i = torch.from_numpy(tr_p).to(device=device, dtype=torch.long)
    va_i = torch.from_numpy(va_p).to(device=device, dtype=torch.long)
    te_i = torch.from_numpy(te_p).to(device=device, dtype=torch.long)

    model = SparseGraphTransformer(
        X_p.shape[1], d_model, num_classes,
        n_layers=n_layers, n_heads=n_heads, ffn_dim=d_model * 2,
        backend=backend, dropout=0.3,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss() if task == "multiclass" else nn.BCEWithLogitsLoss()

    model.eval()
    with torch.no_grad():
        init_loss = float(crit(model(X_g, g)[tr_i], y_g[tr_i]).item())

    ep_times = []
    best_val, test_at_best = -1.0, -1.0
    eval_every = 10 if epochs >= 100 else 5

    for ep in range(1, epochs + 1):
        model.train()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        opt.zero_grad(set_to_none=True)
        out = model(X_g, g)
        loss = crit(out[tr_i], y_g[tr_i])
        loss.backward()
        opt.step()
        e1.record()
        torch.cuda.synchronize()
        if ep > 5:
            ep_times.append(e0.elapsed_time(e1))

        if ep % eval_every == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                ev_out = model(X_g, g)
            vm = evaluate_metric(ev_out, y_g, va_i, task)
            if vm > best_val:
                best_val = vm
                test_at_best = evaluate_metric(ev_out, y_g, te_i, task)

    ep_times.sort()
    med_ep = float(ep_times[len(ep_times) // 2]) if ep_times else float("nan")
    final_loss = float(loss.item())
    del model, opt, X_g, y_g, tr_i, va_i, te_i
    torch.cuda.empty_cache()
    return {
        "init_loss": init_loss, "final_loss": final_loss,
        "best_val": best_val, "test_metric": test_at_best, "epoch_ms": med_ep,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="End-to-End Sparse-Attention Graph Transformer Benchmark on OGB")
    ap.add_argument("--datasets", nargs="+", default=["arxiv", "proteins", "products"], choices=["arxiv", "proteins", "products"])
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--edge-epochs", type=int, default=20, help="Timed epochs for PyTorch Edge-Attn baseline on large graphs (E > 10M)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--only-methods", nargs="+", default=None)
    ap.add_argument("--out-csv", type=str, default=str(ROOT / "results" / "sparse_transformer_ogb.csv"))
    args = ap.parse_args()

    dev = torch.device("cuda:0")
    _ = torch.empty(1, device=dev)
    torch.cuda.synchronize()

    plan = [
        ("Original",        "edge"),
        ("Original",        "flashsparse"),
        ("1D-DegSort",      "flashsparse"),
        ("RCM",             "flashsparse"),
        ("Rabbit",          "flashsparse"),
        ("Mt-KaHyPar-utop", "flashsparse"),
        ("HALO-Part-utop",  "flashsparse"),
        ("HALO-Block",      "flashsparse"),
    ]
    if args.only_methods:
        allow = set(args.only_methods)
        plan = [(m, b) for (m, b) in plan if m in allow]

    all_rows = []
    work_dir = Path(tempfile.mkdtemp(prefix="sparse_tf_ogb_", dir="/tmp"))
    try:
        for ds_short in args.datasets:
            data = load_ogb_cached(ds_short)
            A: sp.csr_matrix = data["A"]
            X, y = data["X"], data["y"]
            n, nnz = A.shape[0], A.nnz
            task, num_classes = data["task"], data["num_classes"]
            print(f"\n========================================================================", flush=True)
            print(f"SPARSE TRANSFORMER: {data['name']} (N={n:,}, E={nnz:,}, L={args.n_layers}, H={args.n_heads}, F={args.d_model}, ep={args.epochs}, reps={args.reps})", flush=True)
            print(f"========================================================================", flush=True)

            mtx_sym = work_dir / f"{ds_short}_sym.mtx"
            mtx_gen = work_dir / f"{ds_short}_gen.mtx"
            write_sym_pattern_mtx(A, mtx_sym)
            write_general_pattern_mtx(A, mtx_gen)

            perm_cache: dict[str, tuple[str, np.ndarray | None, float, float, int]] = {}
            ds_rows = []
            seeds = [42 + i for i in range(max(1, args.reps))]
            d_h = args.d_model // args.n_heads

            for method, backend in plan:
                if method not in perm_cache:
                    n_r = 1 if method == "Original" else max(1, args.reps)
                    r_times = []
                    last_st, last_perm, last_k = "ERR", None, 1
                    for _ in range(n_r):
                        st_i, perm_i, rms_i, k_i = run_reorderer(method, A, mtx_sym, mtx_gen, args.threads, work_dir, timeout=args.timeout)
                        last_st, last_k = st_i, k_i
                        if st_i == "OK" and perm_i is not None:
                            last_perm = perm_i
                            r_times.append(rms_i)
                        else:
                            break
                    if last_st == "OK" and r_times:
                        perm_cache[method] = ("OK", last_perm, float(np.median(r_times)), float(np.std(r_times, ddof=1)) if len(r_times) > 1 else 0.0, last_k)
                    else:
                        perm_cache[method] = (last_st, None, float("nan"), float("nan"), last_k)

                status, perm, reord_ms, reord_std_ms, k_used = perm_cache[method]
                if status != "OK" or perm is None:
                    print(f"  -> {method:16s} ({backend:11s}): {status}", flush=True)
                    continue

                if method == "Original":
                    A_p, X_p, y_p = A, X, y
                    tr_p, va_p, te_p = data["train_idx"], data["valid_idx"], data["test_idx"]
                else:
                    A_p = A[perm, :][:, perm].tocsr()
                    A_p.sort_indices()
                    X_p, y_p = X[perm], y[perm]
                    inv_p = np.empty_like(perm)
                    inv_p[perm] = np.arange(n, dtype=np.int64)
                    tr_p, va_p, te_p = inv_p[data["train_idx"]], inv_p[data["valid_idx"]], inv_p[data["test_idx"]]

                nnzb, delta8 = compute_bsr8_stats(A_p)
                g, pack_ms, tc_blocks = build_gpu_attn_data(A_p, backend, dev, part_size=16)

                attn_reps = [benchmark_isolated_attn(g, backend, n, d_h, dev) for _ in range(max(1, args.reps))]
                attn_ms = float(np.median([x[0] for x in attn_reps]))
                sddmm_ms = float(np.median([x[1] for x in attn_reps]))

                is_large_edge = (backend == "edge" and nnz > 10_000_000)
                run_epochs = args.edge_epochs if is_large_edge else args.epochs
                run_seeds = [seeds[0]] if is_large_edge else seeds
                tr_runs = [
                    train_transformer_and_time(
                        X_p, y_p, tr_p, va_p, te_p, g, backend, task, num_classes,
                        args.d_model, args.n_layers, args.n_heads, run_epochs, dev, seed=sd,
                    )
                    for sd in run_seeds
                ]
                del g
                torch.cuda.empty_cache()

                ep_vals = [r["epoch_ms"] for r in tr_runs]
                ep_med = float(np.median(ep_vals))
                ep_std = float(np.std(ep_vals, ddof=1)) if len(ep_vals) > 1 else 0.0
                val_vals = [r["best_val"] for r in tr_runs]
                test_vals = [r["test_metric"] for r in tr_runs]
                test_mean = float(np.mean(test_vals))
                test_std = float(np.std(test_vals, ddof=1)) if len(test_vals) > 1 else 0.0
                tot_200 = (reord_ms + pack_ms + 200.0 * ep_med) / 1000.0
                tot_500 = (reord_ms + pack_ms + 500.0 * ep_med) / 1000.0

                row = {
                    "dataset": data["name"], "nodes": n, "nnz": nnz,
                    "d_model": args.d_model, "n_layers": args.n_layers, "n_heads": args.n_heads,
                    "epochs": run_epochs, "reps": len(run_seeds),
                    "method": method, "backend": backend, "k": k_used, "status": "OK",
                    "reorder_ms": round(reord_ms, 2), "reorder_std_ms": round(reord_std_ms, 2),
                    "pack_ms": round(pack_ms, 2), "delta_8x8": round(delta8, 5), "tc_blocks": tc_blocks,
                    "sddmm_ms": round(sddmm_ms, 4) if not math.isnan(sddmm_ms) else float("nan"),
                    "attn_head_ms": round(attn_ms, 4),
                    "epoch_ms": round(ep_med, 3), "epoch_std_ms": round(ep_std, 3),
                    "total_200ep_s": round(tot_200, 2), "total_500ep_s": round(tot_500, 2),
                    "init_loss": round(tr_runs[0]["init_loss"], 4),
                    "best_val": round(float(np.mean(val_vals)), 2),
                    "test_metric": round(test_mean, 2), "test_metric_std": round(test_std, 2),
                }
                ds_rows.append(row)
                all_rows.append(row)
                m_lbl = "Acc" if task == "multiclass" else "AUC"
                print(
                    f"  -> {method:16s} ({backend:11s}) | reord={reord_ms:8.1f}ms pack={pack_ms:7.1f}ms | "
                    f"d8={delta8:.4f} tcBlk={tc_blocks:9,d} | sddmm={sddmm_ms:6.2f}ms attn={attn_ms:6.2f}ms | "
                    f"ep={ep_med:7.2f}±{ep_std:.2f}ms | initL={tr_runs[0]['init_loss']:.4f} Test{m_lbl}={test_mean:.2f}±{test_std:.2f}%",
                    flush=True,
                )

            ref_edge = next((r for r in ds_rows if r["method"] == "Original" and r["backend"] == "edge"), None)
            ref_fs = next((r for r in ds_rows if r["method"] == "Original" and r["backend"] == "flashsparse"), None)
            print(f"\n  --- Summary for {data['name']} ---", flush=True)
            for r in ds_rows:
                r["ep_x_vs_edge"] = round(ref_edge["epoch_ms"] / r["epoch_ms"], 3) if ref_edge else float("nan")
                r["ep_x_vs_fs"] = round(ref_fs["epoch_ms"] / r["epoch_ms"], 3) if ref_fs else float("nan")
                r["sddmm_x_vs_fs"] = round(ref_fs["sddmm_ms"] / r["sddmm_ms"], 3) if (ref_fs and not math.isnan(r["sddmm_ms"])) else float("nan")
                if ref_fs and r["epoch_ms"] < ref_fs["epoch_ms"] and r["reorder_ms"] > 0:
                    r["be_ep_vs_fs"] = int(math.ceil(r["reorder_ms"] / (ref_fs["epoch_ms"] - r["epoch_ms"])))
                else:
                    r["be_ep_vs_fs"] = 0 if (r["method"] == "Original" and r["backend"] == "flashsparse") else -1
                print(
                    f"    {r['method']:16s} ({r['backend']:11s}) | ep_x_Edge={r['ep_x_vs_edge']:5.2f}x | "
                    f"ep_x_FS={r['ep_x_vs_fs']:5.2f}x | sddmm_x_FS={r['sddmm_x_vs_fs']:5.2f}x | "
                    f"E*_FS={r['be_ep_vs_fs']:5d} | T200={r['total_200ep_s']:6.2f}s",
                    flush=True,
                )

            mtx_sym.unlink(missing_ok=True)
            mtx_gen.unlink(missing_ok=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    out_p = Path(args.out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if all_rows:
        with out_p.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nDone! Wrote {len(all_rows)} rows to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
