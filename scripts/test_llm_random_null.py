#!/usr/bin/env python3
"""
Statistical Null-Hypothesis Test: High-Sparsity Pruned LLMs vs. Random Graphs
=============================================================================
Tests whether high-sparsity pruned LLM weight masks (s in {0.80, 0.90, 0.95, 0.98},
both Wanda and Magnitude, across MLP and Attention layers of Gemma-2-9B-IT and
Llama-3.1-8B-Instruct) contain genuine 2D partition/community structure beyond
1D degree marginals, calibrated against real community-structured positive controls
(ogbn-arxiv, nd12k).

Two Null Models per Matrix (R=5 exact replicates for CM, R=3 for ER):
  1. ER (i.i.d. Erdos-Renyi): exact same (N, M, nnz), uniform random positions.
  2. CM (Exact Degree-Preserving Bipartite Configuration Model): preserves the EXACT
     row-degree and column-degree sequences of the real matrix via fast C++ stub
     shuffling + collision-resolving double-edge swaps + 2*nnz Maslov-Sneppen swaps
     (asserting zero duplicates & 100% identical degree sequences).

Four Complementary Observables (Algorithm-Independent + Partitioning):
  1. Normalized bipartite spectral gap sigma_2 & mean sigma_{2:6} of D_R^{-1/2} A D_C^{-1/2}
     (algorithm-independent Cheeger bound on best possible partition conductance).
  2. Exact 2x2 butterfly (4-cycle) count B(A) = (||A A^T||_F^2 - sum d_r^2 - sum d_c^2 + nnz)/4
     (atomic 2D co-clustering excess beyond exact degree marginals).
  3. Achievable 8x8 hardware blocking: delta_{8x8} and empty-tile % under 1D-DegSort & HALO-Block.
  4. Achievable k=64 hypergraph cut: normalized KM1 / nnz under HALO-Part (k=64).
"""

from __future__ import annotations

import csv
import ctypes
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/data/models/francescopio.monaco/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
HALO_BENCH = ROOT / "build" / "halo_bench"
C4_PARQUET = Path("/home/francescopio.monaco/prun/prun/datasets/c4/c4_train_subset.parquet")
ARXIV_NPZ = Path("/tmp/ogb_gnn_data/arxiv_parsed_v1.npz")
ND12K_MTX = Path("/data/matrices/nd12k/nd12k.mtx")

RE_METRIC = re.compile(r"<Metric>\[([^\]]+)\]\s+([0-9eE.+\-]+)")

# Tiny fast C++ shared library for exact degree-preserving bipartite CM sampling
# (stub shuffle + duplicate resolution + Maslov-Sneppen double-edge swaps)
CM_CPP_SRC = r"""
#include <algorithm>
#include <cstdint>
#include <unordered_set>
#include <vector>

static inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint64_t pack_edge(uint32_t r, uint32_t c) {
    return (static_cast<uint64_t>(r) << 32) | static_cast<uint64_t>(c);
}

extern "C" int sample_bipartite_cm(
    const uint32_t* in_rows,
    const uint32_t* in_cols,
    size_t nnz,
    uint64_t seed,
    size_t extra_swap_mult,
    uint32_t* out_rows,
    uint32_t* out_cols
) {
    if (nnz == 0) return 0;
    uint64_t rng = seed ? seed : 0x123456789abcdefULL;

    // Start from the exact simple graph (0 duplicates, exact row & col degrees)
    std::unordered_set<uint64_t> edge_set;
    edge_set.reserve(static_cast<size_t>(nnz * 1.5));
    for (size_t i = 0; i < nnz; ++i) {
        out_rows[i] = in_rows[i];
        out_cols[i] = in_cols[i];
        edge_set.insert(pack_edge(in_rows[i], in_cols[i]));
    }

    // Pure Maslov-Sneppen double-edge swaps: preserves exact simplicity & exact row/col degrees at every step!
    // Target: extra_swap_mult * nnz successful swaps (capped at 4x attempts so dense columns never hang).
    const size_t target_swaps = nnz * extra_swap_mult;
    const size_t max_attempts = target_swaps * 4;
    size_t done = 0;
    for (size_t att = 0; att < max_attempts && done < target_swaps; ++att) {
        size_t i = static_cast<size_t>(splitmix64(rng) % nnz);
        size_t j = static_cast<size_t>(splitmix64(rng) % nnz);
        if (i == j) continue;
        uint32_t r1 = out_rows[i], c1 = out_cols[i];
        uint32_t r2 = out_rows[j], c2 = out_cols[j];
        if (r1 == r2 || c1 == c2) continue;
        uint64_t e_new1 = pack_edge(r1, c2);
        uint64_t e_new2 = pack_edge(r2, c1);
        if (edge_set.find(e_new1) != edge_set.end()) continue;
        if (edge_set.find(e_new2) != edge_set.end()) continue;
        edge_set.erase(pack_edge(r1, c1));
        edge_set.erase(pack_edge(r2, c2));
        edge_set.insert(e_new1);
        edge_set.insert(e_new2);
        out_cols[i] = c2;
        out_cols[j] = c1;
        ++done;
    }
    return 0;
}
"""


def compile_cm_lib(work_dir: Path) -> ctypes.CDLL:
    cpp_p = work_dir / "cm_sampler.cpp"
    so_p = work_dir / "libcm_sampler.so"
    cpp_p.write_text(CM_CPP_SRC)
    subprocess.run(
        ["g++", "-O3", "-shared", "-fPIC", "-std=c++17", str(cpp_p), "-o", str(so_p)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_p))
    lib.sample_bipartite_cm.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.sample_bipartite_cm.restype = ctypes.c_int
    return lib


def sample_cm_csr(
    A: sp.csr_matrix, lib: ctypes.CDLL, seed: int, extra_swap_mult: int = 2
) -> sp.csr_matrix:
    coo = A.tocoo()
    in_r = np.ascontiguousarray(coo.row, dtype=np.uint32)
    in_c = np.ascontiguousarray(coo.col, dtype=np.uint32)
    nnz = in_r.size
    out_r = np.empty_like(in_r)
    out_c = np.empty_like(in_c)
    rc = lib.sample_bipartite_cm(
        in_r.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        in_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        nnz,
        seed,
        extra_swap_mult,
        out_r.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
    )
    if rc != 0:
        raise RuntimeError(f"CM sampler failed (rc={rc})")
    B = sp.csr_matrix(
        (np.ones(nnz, dtype=np.float32), (out_r.astype(np.int32), out_c.astype(np.int32))),
        shape=A.shape,
    )
    B.sum_duplicates()
    # Strict verification: simple graph + exact same nnz + exact same row & col degrees!
    assert B.nnz == A.nnz, f"CM nnz mismatch: {B.nnz} != {A.nnz}"
    assert np.array_equal(np.diff(B.indptr), np.diff(A.indptr)), "CM row degrees changed!"
    cdeg_a = np.bincount(coo.col, minlength=A.shape[1])
    cdeg_b = np.bincount(B.indices, minlength=A.shape[1])
    assert np.array_equal(cdeg_a, cdeg_b), "CM col degrees changed!"
    return B


def sample_er_csr(shape: tuple[int, int], nnz: int, seed: int) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    n, m = shape
    tot = n * m
    # Fast collision-free sampling without allocating size-tot array
    keys = np.empty(0, dtype=np.int64)
    while keys.size < nnz:
        need = nnz - keys.size
        draw = int(need * 1.15) + 1024
        cand = rng.integers(0, tot, size=draw, dtype=np.int64)
        keys = np.unique(np.concatenate([keys, cand]))
    if keys.size > nnz:
        keys = rng.choice(keys, size=nnz, replace=False)
    r = (keys // m).astype(np.int32)
    c = (keys % m).astype(np.int32)
    B = sp.csr_matrix((np.ones(nnz, dtype=np.float32), (r, c)), shape=shape)
    B.sort_indices()
    return B


def compute_bipartite_spectrum(A: sp.csr_matrix, k_sv: int = 6) -> tuple[float, float]:
    """Top nontrivial singular values sigma_2 and mean(sigma_{2..k_sv}) of D_R^{-1/2} A D_C^{-1/2}."""
    dr = np.asarray(A.sum(axis=1)).reshape(-1).astype(np.float64)
    dc = np.asarray(A.sum(axis=0)).reshape(-1).astype(np.float64)
    inv_dr = np.where(dr > 0, 1.0 / np.sqrt(np.maximum(dr, 1e-12)), 0.0)
    inv_dc = np.where(dc > 0, 1.0 / np.sqrt(np.maximum(dc, 1e-12)), 0.0)
    A_norm = sp.diags(inv_dr) @ A.astype(np.float64) @ sp.diags(inv_dc)
    # Deterministic starting vector v0 so svds is reproducible
    rng = np.random.default_rng(12345)
    v0 = rng.standard_normal(min(A.shape))
    svals = svds(A_norm, k=k_sv, which="LM", tol=1e-3, v0=v0, return_singular_vectors=False)
    svals = np.sort(svals)[::-1]
    # svals[0] is the trivial Perron singular value (~1.0); svals[1] is sigma_2!
    sigma2 = float(svals[1])
    sigma_2_k = float(np.mean(svals[1:k_sv]))
    return sigma2, sigma_2_k


def compute_exact_butterflies(A: sp.csr_matrix, device: torch.device) -> float:
    """
    Exact 2x2 butterfly (4-cycle) count B(A) = (||A A^T||_F^2 - sum d_r^2 - sum d_c^2 + nnz) / 4.
    Uses GPU dense/sparse Gram matrix when min(N, M) <= 16384 (exact in ~2 ms!),
    and exact sparse (A @ A.T) on CPU for larger sparse graphs (ogbn-arxiv / nd12k).
    """
    n, m = A.shape
    dr = np.asarray(A.sum(axis=1)).reshape(-1).astype(np.float64)
    dc = np.asarray(A.sum(axis=0)).reshape(-1).astype(np.float64)
    sum_dr2 = float(np.sum(dr * dr))
    sum_dc2 = float(np.sum(dc * dc))
    nnz = float(A.nnz)

    if min(n, m) <= 16384:
        # Compute G = A A^T (if n <= m) or A^T A (if m < n) on H200 GPU in ~2 ms!
        if n <= m:
            dense = torch.from_numpy(A.toarray()).to(device=device, dtype=torch.float32)
            G = dense @ dense.T
        else:
            dense = torch.from_numpy(A.toarray()).to(device=device, dtype=torch.float32)
            G = dense.T @ dense
        frob2 = float((G.double() * G.double()).sum().item())
        del dense, G
        torch.cuda.empty_cache()
    else:
        # Exact sparse Gram matrix (A @ A.T) on CPU for sparse graphs
        G_sp = (A @ A.T).tocsr()
        frob2 = float(np.sum(G_sp.data.astype(np.float64) ** 2))
        del G_sp

    bf = (frob2 - sum_dr2 - sum_dc2 + nnz) / 4.0
    return max(0.0, bf)


def compute_1d_degsort_block8(A: sp.csr_matrix) -> tuple[float, float]:
    """Exact 8x8 block density and empty-tile % after sorting rows & cols by descending degree."""
    dr = np.asarray(A.sum(axis=1)).reshape(-1)
    dc = np.asarray(A.sum(axis=0)).reshape(-1)
    rp = np.argsort(-dr, kind="mergesort")
    cp = np.argsort(-dc, kind="mergesort")
    inv_r = np.empty_like(rp)
    inv_r[rp] = np.arange(A.shape[0])
    inv_c = np.empty_like(cp)
    inv_c[cp] = np.arange(A.shape[1])
    coo = A.tocoo()
    br = (inv_r[coo.row] >> 3).astype(np.int64)
    bc = (inv_c[coo.col] >> 3).astype(np.int64)
    nb_r = (A.shape[0] + 7) // 8
    nb_c = (A.shape[1] + 7) // 8
    nnzb = int(np.unique(br * nb_c + bc).size)
    tot_tiles = nb_r * nb_c
    delta8 = A.nnz / (nnzb * 64.0) if nnzb > 0 else 0.0
    empty_pct = 100.0 * (1.0 - nnzb / tot_tiles) if tot_tiles > 0 else 0.0
    return delta8, empty_pct


def write_csr_mtx(A: sp.csr_matrix, out_path: Path) -> None:
    coo = A.tocoo()
    m, n = A.shape
    nnz = coo.nnz
    with out_path.open("wb") as f:
        f.write(f"%%MatrixMarket matrix coordinate pattern general\n{m} {n} {nnz}\n".encode())
        chunk = 500_000
        for s in range(0, nnz, chunk):
            e = min(nnz, s + chunk)
            lines = [f"{r+1} {c+1}\n" for r, c in zip(coo.row[s:e].tolist(), coo.col[s:e].tolist())]
            f.write("".join(lines).encode())


def run_halo_block_and_part64(A: sp.csr_matrix, work_dir: Path, threads: int = 64) -> dict[str, float]:
    mtx_p = work_dir / "tmp_null.mtx"
    write_csr_mtx(A, mtx_p)
    try:
        # 1) HALO-Block (b=8, K=8)
        r_blk = subprocess.run(
            [str(HALO_BENCH), str(mtx_p), "--mode", "block", "--b", "8", "--K", "8",
             "--threads", str(threads), "--reps", "1"],
            capture_output=True, text=True, check=True,
        )
        m_blk = {k: float(v) for k, v in RE_METRIC.findall(r_blk.stdout + "\n" + r_blk.stderr)}
        tot_tiles = ((A.shape[0] + 7) // 8) * ((A.shape[1] + 7) // 8)
        nnzb = m_blk.get("ntiles_bxb", float("nan"))
        empty_pct = 100.0 * (1.0 - nnzb / tot_tiles) if tot_tiles > 0 else float("nan")

        # 2) HALO-Part (k=64, hypergraph/graph multilevel)
        r_pt = subprocess.run(
            [str(HALO_BENCH), str(mtx_p), "--mode", "part", "--part-algo", "multilevel",
             "--nparts", "64", "--eval-k", "64", "--part-eps", "0.05",
             "--b", "8", "--K", "8", "--threads", str(threads), "--reps", "1"],
            capture_output=True, text=True, check=True,
        )
        m_pt = {k: float(v) for k, v in RE_METRIC.findall(r_pt.stdout + "\n" + r_pt.stderr)}
        km1_norm = m_pt.get("km1_cut", float("nan")) / max(1, A.nnz)
        return {
            "halo_d8": m_blk.get("delta_hw", float("nan")),
            "halo_empty8_pct": empty_pct,
            "part64_km1_per_nnz": km1_norm,
        }
    finally:
        mtx_p.unlink(missing_ok=True)


def extract_llm_layers(
    model_id: str, target_layers: list[str], device: torch.device
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Load LLM offline, collect 32-seq C4 Wanda activation norms, return (W_cpu, s_col_cpu) and free VRAM."""
    print(f"[LLM] Loading {model_id} offline...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
    )
    model.eval()

    ds = load_dataset("parquet", data_files=str(C4_PARQUET), split="train")
    calib = []
    for item in ds:
        txt = item.get("text", "")
        if len(txt) < 400:
            continue
        enc = tok(txt, truncation=True, max_length=512, return_tensors="pt")
        if enc["input_ids"].shape[1] >= 256:
            calib.append(enc["input_ids"])
        if len(calib) >= 32:
            break

    mods = dict(model.named_modules())
    sq_sum: dict[str, torch.Tensor] = {}
    hooks = []

    def make_hook(lname: str):
        def _h(_m, inp):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            sq = (x * x).sum(dim=0)
            sq_sum[lname] = sq if lname not in sq_sum else (sq_sum[lname] + sq)
        return _h

    for ln in target_layers:
        hooks.append(mods[ln].register_forward_pre_hook(make_hook(ln)))
    with torch.no_grad():
        for ids in calib:
            model(ids.to(device))
    for h in hooks:
        h.remove()

    out = {}
    for ln in target_layers:
        W = mods[ln].weight.detach().float().cpu()
        s_col = torch.sqrt(sq_sum[ln].cpu().clamp_min(1e-12))
        out[ln] = (W, s_col)
    del model
    torch.cuda.empty_cache()
    print(f"[LLM] Extracted {len(out)} layers from {model_id} and freed GPU.", flush=True)
    return out


def prune_to_csr(W: torch.Tensor, s_col: torch.Tensor, mode: str, sparsity: float) -> sp.csr_matrix:
    if mode == "wanda_global":
        score = W.abs() * s_col.unsqueeze(0)
        flat = score.view(-1)
        k_pr = int(round(sparsity * flat.numel()))
        th = torch.kthvalue(flat, k_pr).values
        mask = (score > th).numpy()
    elif mode == "wanda_row":
        score = W.abs() * s_col.unsqueeze(0)
        k_pr = int(round(sparsity * W.shape[1]))
        th = torch.kthvalue(score, k_pr, dim=1, keepdim=True).values
        mask = (score > th).numpy()
    elif mode == "mag_global":
        score = W.abs()
        flat = score.view(-1)
        k_pr = int(round(sparsity * flat.numel()))
        th = torch.kthvalue(flat, k_pr).values
        mask = (score > th).numpy()
    else:
        raise ValueError(mode)
    r, c = np.nonzero(mask)
    A = sp.csr_matrix((np.ones(r.size, dtype=np.float32), (r.astype(np.int32), c.astype(np.int32))), shape=W.shape)
    A.sort_indices()
    return A


def eval_matrix_bundle(
    A: sp.csr_matrix, work_dir: Path, device: torch.device, threads: int = 64
) -> dict[str, float]:
    s2, s2_6 = compute_bipartite_spectrum(A, k_sv=6)
    bf = compute_exact_butterflies(A, device)
    d8_1d, emp_1d = compute_1d_degsort_block8(A)
    halo = run_halo_block_and_part64(A, work_dir, threads=threads)
    return {
        "sigma2": s2,
        "sigma2_6": s2_6,
        "butterflies": bf,
        "deg1d_d8": d8_1d,
        "deg1d_empty8_pct": emp_1d,
        **halo,
    }


def main() -> int:
    t0 = time.time()
    device = torch.device("cuda:0")
    work_dir = Path(tempfile.mkdtemp(prefix="llm_null_test_", dir="/tmp"))
    try:
        cm_lib = compile_cm_lib(work_dir)
        print("[Init] Compiled C++ Maslov-Sneppen bipartite Configuration Model sampler.", flush=True)

        # Collect test matrices: (group, name, prune_mode, target_sparsity, csr_matrix)
        cases: list[tuple[str, str, str, float, sp.csr_matrix]] = []

        # 1. Gemma-2-9B-IT
        gemma_layers = [
            "model.layers.20.mlp.down_proj",
            "model.layers.20.mlp.up_proj",
            "model.layers.20.self_attn.q_proj",
        ]
        gemma_data = extract_llm_layers("google/gemma-2-9b-it", gemma_layers, device)
        for sp_val in [0.80, 0.90, 0.95, 0.98]:
            W, sc = gemma_data["model.layers.20.mlp.down_proj"]
            cases.append(("LLM_MLP", "Gemma2-9B L20.down", "wanda_global", sp_val, prune_to_csr(W, sc, "wanda_global", sp_val)))
        for sp_val in [0.90, 0.95, 0.98]:
            W, sc = gemma_data["model.layers.20.mlp.down_proj"]
            cases.append(("LLM_MLP", "Gemma2-9B L20.down", "wanda_row", sp_val, prune_to_csr(W, sc, "wanda_row", sp_val)))
            cases.append(("LLM_MLP", "Gemma2-9B L20.down", "mag_global", sp_val, prune_to_csr(W, sc, "mag_global", sp_val)))
            W_up, sc_up = gemma_data["model.layers.20.mlp.up_proj"]
            cases.append(("LLM_MLP", "Gemma2-9B L20.up", "wanda_global", sp_val, prune_to_csr(W_up, sc_up, "wanda_global", sp_val)))
            W_q, sc_q = gemma_data["model.layers.20.self_attn.q_proj"]
            cases.append(("LLM_Attn", "Gemma2-9B L20.q_proj", "wanda_global", sp_val, prune_to_csr(W_q, sc_q, "wanda_global", sp_val)))
        del gemma_data

        # 2. Llama-3.1-8B-Instruct
        llama_layers = [
            "model.layers.16.mlp.down_proj",
            "model.layers.16.self_attn.q_proj",
        ]
        llama_data = extract_llm_layers("meta-llama/Llama-3.1-8B-Instruct", llama_layers, device)
        for sp_val in [0.90, 0.95, 0.98]:
            W, sc = llama_data["model.layers.16.mlp.down_proj"]
            cases.append(("LLM_MLP", "Llama3.1-8B L16.down", "wanda_global", sp_val, prune_to_csr(W, sc, "wanda_global", sp_val)))
            cases.append(("LLM_MLP", "Llama3.1-8B L16.down", "mag_global", sp_val, prune_to_csr(W, sc, "mag_global", sp_val)))
            W_q, sc_q = llama_data["model.layers.16.self_attn.q_proj"]
            cases.append(("LLM_Attn", "Llama3.1-8B L16.q_proj", "wanda_global", sp_val, prune_to_csr(W_q, sc_q, "wanda_global", sp_val)))
        del llama_data

        # 3. Positive-Control Real Graphs (community-structured!)
        if ARXIV_NPZ.is_file():
            z = np.load(ARXIV_NPZ)
            n_arx = int(z["num_nodes"])
            A_arx = sp.csr_matrix(
                (np.ones(len(z["indices"]), dtype=np.float32), z["indices"], z["indptr"]),
                shape=(n_arx, n_arx),
            )
            sp_arx = 1.0 - A_arx.nnz / (n_arx * n_arx)
            cases.append(("PosCtrl_Graph", "ogbn-arxiv", "natural", sp_arx, A_arx))
        if ND12K_MTX.is_file():
            from scipy.io import mmread
            A_nd = mmread(str(ND12K_MTX)).tocsr()
            A_nd.data[:] = 1.0
            A_nd.sum_duplicates()
            A_nd.data[:] = 1.0
            sp_nd = 1.0 - A_nd.nnz / (A_nd.shape[0] * A_nd.shape[1])
            cases.append(("PosCtrl_Mesh", "nd12k", "natural", sp_nd, A_nd))

        R_CM = 5
        R_ER = 3
        rows_out = []

        print(f"\n[Run] Evaluating {len(cases)} matrices against CM (R={R_CM}) and ER (R={R_ER}) null models...", flush=True)
        for group, name, pmode, sp_val, A in cases:
            real_m = eval_matrix_bundle(A, work_dir, device, threads=64)

            # Evaluate R_CM Configuration-Model replicates (exact row & col degrees!)
            cm_list = []
            for rep in range(R_CM):
                A_cm = sample_cm_csr(A, cm_lib, seed=1000 + rep * 17, extra_swap_mult=5)
                # Full HALO on first 3 reps (and exact spectrum + butterflies on all 5 reps for tight z-scores!)
                s2, s2_6 = compute_bipartite_spectrum(A_cm, k_sv=6)
                bf = compute_exact_butterflies(A_cm, device)
                d8_1d, emp_1d = compute_1d_degsort_block8(A_cm)
                if rep < 3:
                    halo = run_halo_block_and_part64(A_cm, work_dir, threads=64)
                else:
                    halo = {"halo_d8": float("nan"), "halo_empty8_pct": float("nan"), "part64_km1_per_nnz": float("nan")}
                cm_list.append({"sigma2": s2, "sigma2_6": s2_6, "butterflies": bf,
                                "deg1d_d8": d8_1d, "deg1d_empty8_pct": emp_1d, **halo})

            # Evaluate R_ER Erdos-Renyi replicates
            er_list = []
            for rep in range(R_ER):
                A_er = sample_er_csr(A.shape, A.nnz, seed=2000 + rep * 31)
                s2, s2_6 = compute_bipartite_spectrum(A_er, k_sv=6)
                bf = compute_exact_butterflies(A_er, device)
                d8_1d, emp_1d = compute_1d_degsort_block8(A_er)
                if rep == 0:
                    halo = run_halo_block_and_part64(A_er, work_dir, threads=64)
                else:
                    halo = {"halo_d8": float("nan"), "halo_empty8_pct": float("nan"), "part64_km1_per_nnz": float("nan")}
                er_list.append({"sigma2": s2, "sigma2_6": s2_6, "butterflies": bf,
                                "deg1d_d8": d8_1d, "deg1d_empty8_pct": emp_1d, **halo})

            def agg(lst: list[dict], key: str) -> tuple[float, float]:
                vals = [d[key] for d in lst if not math.isnan(d[key])]
                if not vals:
                    return float("nan"), float("nan")
                return float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)

            cm_s2, cm_s2_sd = agg(cm_list, "sigma2")
            er_s2, _ = agg(er_list, "sigma2")
            cm_bf, cm_bf_sd = agg(cm_list, "butterflies")
            er_bf, _ = agg(er_list, "butterflies")
            cm_d8, cm_d8_sd = agg(cm_list, "halo_d8")
            er_d8, _ = agg(er_list, "halo_d8")
            cm_emp, _ = agg(cm_list, "halo_empty8_pct")
            er_emp, _ = agg(er_list, "halo_empty8_pct")
            cm_km1, cm_km1_sd = agg(cm_list, "part64_km1_per_nnz")
            er_km1, _ = agg(er_list, "part64_km1_per_nnz")

            bf_ratio_cm = real_m["butterflies"] / max(cm_bf, 1.0)
            bf_z_cm = (real_m["butterflies"] - cm_bf) / max(cm_bf_sd, 1.0)
            s2_z_cm = (real_m["sigma2"] - cm_s2) / max(cm_s2_sd, 1e-6)
            d8_ratio_cm = real_m["halo_d8"] / max(cm_d8, 1e-9)
            km1_ratio_cm = real_m["part64_km1_per_nnz"] / max(cm_km1, 1e-9)

            row = {
                "group": group, "matrix": name, "prune_mode": pmode,
                "shape": f"{A.shape[0]}x{A.shape[1]}", "nnz": A.nnz, "sparsity": round(sp_val, 5),
                "sigma2_real": round(real_m["sigma2"], 5),
                "sigma2_cm": round(cm_s2, 5), "sigma2_cm_sd": round(cm_s2_sd, 5), "sigma2_er": round(er_s2, 5),
                "sigma2_z_cm": round(s2_z_cm, 1),
                "bf_real": round(real_m["butterflies"], 1),
                "bf_cm": round(cm_bf, 1), "bf_er": round(er_bf, 1),
                "bf_ratio_cm": round(bf_ratio_cm, 4), "bf_z_cm": round(bf_z_cm, 1),
                "deg1d_d8": round(real_m["deg1d_d8"], 5),
                "halo_d8_real": round(real_m["halo_d8"], 5),
                "halo_d8_cm": round(cm_d8, 5), "halo_d8_er": round(er_d8, 5),
                "halo_d8_ratio_cm": round(d8_ratio_cm, 4),
                "emp8_real_pct": round(real_m["halo_empty8_pct"], 2),
                "emp8_cm_pct": round(cm_emp, 2), "emp8_er_pct": round(er_emp, 2),
                "km1_real": round(real_m["part64_km1_per_nnz"], 5),
                "km1_cm": round(cm_km1, 5), "km1_er": round(er_km1, 5),
                "km1_ratio_cm": round(km1_ratio_cm, 4),
            }
            rows_out.append(row)
            print(
                f"  {name:22s} {pmode:12s} s={sp_val:.3f} | "
                f"s2: Real={real_m['sigma2']:.4f} CM={cm_s2:.4f} ER={er_s2:.4f} | "
                f"BF/CM={bf_ratio_cm:6.3f}x | "
                f"d8: Real={real_m['halo_d8']:.4f} CM={cm_d8:.4f} ER={er_d8:.4f} ({d8_ratio_cm:.2f}x) | "
                f"KM1/nnz: Real={real_m['part64_km1_per_nnz']:.4f} CM={cm_km1:.4f} ({km1_ratio_cm:.2f}x)",
                flush=True,
            )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    out_csv = ROOT / "results" / "llm_random_null_hypothesis.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print(f"\nDone in {time.time() - t0:.1f}s! Wrote {len(rows_out)} rows to {out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
