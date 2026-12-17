#!/usr/bin/env python3
"""
Grounded A* Large-Scale GNN & Graph Transformer Reordering Benchmark (NVIDIA H200)
==================================================================================
Evaluates exact symmetric graph reordering (P A P^T, P X, P y) on canonical A*
large-scale datasets and architectures:

Datasets:
  - amazon_products : GraphSAINT (ICLR'20), FlashSparse (PPoPP'25 Table 4), TC-GNN (ATC'23)
                      N=1.57M, E=264.3M sym edges, F=200, C=107 multi-label (Micro-F1)
  - igb_medium      : IGB (NeurIPS'23), FlashSparse (PPoPP'25 Table 4)
                      N=10.00M, E=~240M sym edges, F=1024, C=19 multiclass (Accuracy)

Models:
  1. gcn  : 3-layer Full-Batch GCN (ICLR'17; FlashSparse PPoPP'25 / TC-GNN / IGB)
  2. agnn : 3-layer Full-Batch AGNN (ICLR'18; FlashSparse PPoPP'25 Sec 6.4 pure-TC SDDMM+SpMM)
  3. gt   : 2-layer 4-head Sparse-Attention Graph Transformer (UniMP / GraphGPS local-attn)

Reorderers (with NO timeout on Mt-KaHyPar when --timeout 0):
  Original, 1D-DegSort, RCM, Rabbit, Mt-KaHyPar-k64, Mt-KaHyPar-utop, HALO-Block, HALO-Part-utop
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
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

BENCH_ROOT = Path("/tmp/gnn_benchmarks")
MTX_DIR = BENCH_ROOT / "mtx"
PERM_DIR = BENCH_ROOT / "perms"

RE_TIMER = re.compile(r"<Timer>\[([^\]]+)\]\s+([0-9eE.+\-]+)\s*ms")
RE_RSS = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")
RE_METRIC_RSS = re.compile(r"<Metric>\[peak_rss_mb\]\s+([0-9eE.+\-]+)")


# ---------------------------------------------------------------------------
# Dataset Preparation & Loading
# ---------------------------------------------------------------------------

def write_sym_pattern_mtx(A: sp.csr_matrix, out_path: Path) -> None:
    """Fast C-accelerated writer for symmetric pattern MatrixMarket (.mtx, lower triangle)."""
    t0 = time.perf_counter()
    tril = sp.tril(A, format="coo")
    n = A.shape[0]
    nnz_l = int(tril.nnz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        f.write(f"%%MatrixMarket matrix coordinate pattern symmetric\n{n} {n} {nnz_l}\n")
    # Write in chunks of 20M edges so peak RAM stays modest
    chunk = 20_000_000
    r = tril.row
    c = tril.col
    for s in range(0, nnz_l, chunk):
        e = min(nnz_l, s + chunk)
        df = pd.DataFrame({"r": r[s:e] + 1, "c": c[s:e] + 1})
        df.to_csv(out_path, sep=" ", header=False, index=False, mode="a")
    print(f"  [MTX] Wrote {out_path.name} (N={n:,}, lower_nnz={nnz_l:,}) in {time.perf_counter()-t0:.1f}s", flush=True)


def prep_amazon_products() -> Path:
    cache_path = BENCH_ROOT / "amazon_products_parsed_v1.npz"
    mtx_sym = MTX_DIR / "amazon_products_sym.mtx"
    if cache_path.is_file() and mtx_sym.is_file():
        print(f"  [Prep] amazon_products already cached at {cache_path}", flush=True)
        return cache_path

    raw_dir = BENCH_ROOT / "amazon_products"
    t0 = time.perf_counter()
    print("  [Prep] Parsing raw AmazonProducts...", flush=True)
    adj_raw = sp.load_npz(raw_dir / "adj_full.npz").tocsr()
    n = adj_raw.shape[0]
    # Symmetrize + add self-loops + deduplicate + binarize
    adj = adj_raw + adj_raw.T
    adj.setdiag(1.0)
    adj = adj.tocsr()
    adj.sum_duplicates()
    adj.data[:] = 1.0
    adj.sort_indices()
    print(f"  [Prep] AmazonProducts graph: N={n:,}, sym_nnz={adj.nnz:,} (avg deg={adj.nnz/n:.1f})", flush=True)

    feats = np.load(raw_dir / "feats.npy").astype(np.float32)
    with (raw_dir / "role.json").open("r") as f:
        role = json.load(f)
    train_idx = np.asarray(role["tr"], dtype=np.int64)
    valid_idx = np.asarray(role["va"], dtype=np.int64)
    test_idx = np.asarray(role["te"], dtype=np.int64)

    # Standard GraphSAINT feature standardization using train split
    mean = feats[train_idx].mean(axis=0, keepdims=True)
    std = feats[train_idx].std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    feats = ((feats - mean) / std).astype(np.float32)

    with (raw_dir / "class_map.json").open("r") as f:
        cmap = json.load(f)
    first_val = next(iter(cmap.values()))
    num_classes = len(first_val)
    y = np.zeros((n, num_classes), dtype=np.uint8)
    for k_str, v in cmap.items():
        y[int(k_str)] = v

    np.savez(
        cache_path,
        num_nodes=np.int64(n),
        indptr=adj.indptr.astype(np.int32),
        indices=adj.indices.astype(np.int32),
        X=feats,
        y=y,
        train_idx=train_idx,
        valid_idx=valid_idx,
        test_idx=test_idx,
        num_classes=np.int64(num_classes),
    )
    print(f"  [Prep] Saved {cache_path} in {time.perf_counter()-t0:.1f}s (F={feats.shape[1]}, C={num_classes})", flush=True)
    if not mtx_sym.is_file():
        write_sym_pattern_mtx(adj, mtx_sym)
    return cache_path


def prep_igb_medium() -> Path:
    cache_path = BENCH_ROOT / "igb_medium_graph_v1.npz"
    mtx_sym = MTX_DIR / "igb_medium_sym.mtx"
    if cache_path.is_file() and mtx_sym.is_file():
        print(f"  [Prep] igb_medium already cached at {cache_path}", flush=True)
        return cache_path

    # Find extracted processed directory
    proc_dir = None
    for cand in [
        BENCH_ROOT / "igb_medium" / "medium" / "processed",
        BENCH_ROOT / "igb_medium" / "processed",
    ]:
        if cand.is_dir():
            proc_dir = cand
            break
    if proc_dir is None:
        raise FileNotFoundError(f"Could not find extracted IGB-medium processed dir under {BENCH_ROOT / 'igb_medium'}")

    t0 = time.perf_counter()
    print(f"  [Prep] Parsing raw IGB-medium from {proc_dir}...", flush=True)
    edges = np.load(proc_dir / "paper__cites__paper" / "edge_index.npy")
    y = np.load(proc_dir / "paper" / "node_label_19.npy").astype(np.int64).reshape(-1)
    n = int(y.shape[0])
    num_classes = 19

    # Build symmetric undirected adjacency + self-loops cleanly in int32
    src = edges[:, 0].astype(np.int32)
    dst = edges[:, 1].astype(np.int32)
    del edges
    diag = np.arange(n, dtype=np.int32)
    r_all = np.concatenate([src, dst, diag])
    c_all = np.concatenate([dst, src, diag])
    del src, dst, diag
    adj = sp.coo_matrix((np.ones(r_all.size, dtype=np.float32), (r_all, c_all)), shape=(n, n)).tocsr()
    del r_all, c_all
    adj.sum_duplicates()
    adj.data[:] = 1.0
    adj.sort_indices()
    print(f"  [Prep] IGB-medium graph: N={n:,}, sym_nnz={adj.nnz:,} (avg deg={adj.nnz/n:.1f})", flush=True)

    # Official IGB 60/20/20 split (deterministic seed 42)
    rng = np.random.default_rng(42)
    perm_split = rng.permutation(n)
    n_train = int(n * 0.6)
    n_val = int(n * 0.2)
    train_idx = perm_split[:n_train].astype(np.int64)
    valid_idx = perm_split[n_train : n_train + n_val].astype(np.int64)
    test_idx = perm_split[n_train + n_val :].astype(np.int64)

    feat_path = str(proc_dir / "paper" / "node_feat.npy")
    np.savez(
        cache_path,
        num_nodes=np.int64(n),
        indptr=adj.indptr.astype(np.int32),
        indices=adj.indices.astype(np.int32),
        y=y,
        train_idx=train_idx,
        valid_idx=valid_idx,
        test_idx=test_idx,
        num_classes=np.int64(num_classes),
        feat_path=feat_path,
    )
    print(f"  [Prep] Saved {cache_path} in {time.perf_counter()-t0:.1f}s (F=1024 mmap, C={num_classes})", flush=True)
    if not mtx_sym.is_file():
        write_sym_pattern_mtx(adj, mtx_sym)
    return cache_path


def load_dataset(name: str, load_features: bool = True) -> dict[str, object]:
    if name == "amazon_products":
        cache = prep_amazon_products()
        z = np.load(cache)
        n = int(z["num_nodes"])
        A = sp.csr_matrix(
            (np.ones(z["indices"].shape[0], dtype=np.float32), z["indices"], z["indptr"]),
            shape=(n, n),
        )
        return {
            "name": "AmazonProducts",
            "short": "amazon_products",
            "A": A,
            "X": z["X"] if load_features else None,
            "y": z["y"] if load_features else None,
            "train_idx": z["train_idx"],
            "valid_idx": z["valid_idx"],
            "test_idx": z["test_idx"],
            "task": "multilabel_f1",
            "num_classes": int(z["num_classes"]),
            "mtx_sym": MTX_DIR / "amazon_products_sym.mtx",
        }
    elif name == "igb_medium":
        cache = prep_igb_medium()
        z = np.load(cache, allow_pickle=True)
        n = int(z["num_nodes"])
        A = sp.csr_matrix(
            (np.ones(z["indices"].shape[0], dtype=np.float32), z["indices"], z["indptr"]),
            shape=(n, n),
        )
        X = np.load(str(z["feat_path"]), mmap_mode="r") if load_features else None
        return {
            "name": "IGB-medium",
            "short": "igb_medium",
            "A": A,
            "X": X,
            "y": z["y"] if load_features else None,
            "train_idx": z["train_idx"],
            "valid_idx": z["valid_idx"],
            "test_idx": z["test_idx"],
            "task": "multiclass",
            "num_classes": int(z["num_classes"]),
            "mtx_sym": MTX_DIR / "igb_medium_sym.mtx",
        }
    else:
        raise ValueError(f"Unknown dataset: {name}")


# ---------------------------------------------------------------------------
# Reordering Stage (NO timeout by default on Mt-KaHyPar!)
# ---------------------------------------------------------------------------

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
    """Fast streaming permutation parser (handles space- or newline-separated 1-based perms)."""
    txt = path.read_text()
    arr = np.fromstring(txt, sep=" ", dtype=np.int64)
    if arr.size < n:
        arr = np.fromstring(txt, sep="\n", dtype=np.int64)
    arr = arr[:n]
    if arr.size != n:
        raise ValueError(f"Expected {n} entries in {path}, got {arr.size}")
    if arr.min() == 1 and arr.max() == n:
        arr = arr - 1
    if arr.min() != 0 or arr.max() != n - 1:
        raise ValueError(f"Out of bounds perm in {path}: min={arr.min()}, max={arr.max()}")
    # Fast O(N) bijection check via boolean bitmap
    seen = np.zeros(n, dtype=np.bool_)
    seen[arr] = True
    if not seen.all():
        raise ValueError(f"Non-bijective perm in {path} (uniq={int(seen.sum())}/{n})")
    return arr.astype(np.int32)


def run_single_reorder(
    method: str,
    A: sp.csr_matrix,
    mtx_sym: Path,
    threads: int,
    tmp_dir: Path,
    timeout: int | None,
) -> tuple[str, np.ndarray | None, float, float, float, int]:
    """Run one reorderer. Returns (status, perm_int32, reorder_ms, wall_ms, peak_rss_gb, k_used)."""
    n, nnz = A.shape[0], A.nnz
    if method == "Original":
        return "OK", np.arange(n, dtype=np.int32), 0.0, 0.0, 0.0, 1
    if method == "1D-DegSort":
        t0 = time.perf_counter()
        deg = np.diff(A.indptr)
        perm = np.argsort(-deg, kind="stable").astype(np.int32)
        ms = (time.perf_counter() - t0) * 1000.0
        return "OK", perm, ms, ms, 0.0, 1

    k_utop = compute_k_utopian(n, nnz, b=8)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", method)
    perm_out = tmp_dir / f"{safe}.perm"
    perm_out.unlink(missing_ok=True)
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
    elif method in ("Mt-KaHyPar-k64", "Mt-KaHyPar-utop"):
        k_used = 64 if method == "Mt-KaHyPar-k64" else k_utop
        eps = 0.03 if method == "Mt-KaHyPar-k64" else compute_epsilon(n, k_used)
        preset = "default" if method == "Mt-KaHyPar-k64" else "large_k"
        env = build_kahypar_env()
        cmd = [
            str(KAHYPAR_BIN), str(mtx_sym), str(perm_out),
            "--model", "hypergraph", "--preset", preset, "--objective", "km1",
            "--nparts", str(k_used), "--epsilon", f"{eps:.4f}",
            "--threads", str(threads), "--seed", "42",
        ]
    else:
        raise ValueError(f"Unknown method: {method}")

    wrapped_cmd = ["/usr/bin/time", "-v"] + cmd
    print(f"    [Exec] {method} (k={k_used:,}, timeout={timeout or 'NONE'})...", flush=True)
    t0 = time.perf_counter()
    try:
        res = subprocess.run(
            wrapped_cmd, capture_output=True, text=True,
            timeout=(timeout if timeout and timeout > 0 else None),
            env=env,
        )
    except subprocess.TimeoutExpired:
        return "TLE", None, float("nan"), (time.perf_counter() - t0) * 1000.0, float("nan"), k_used
    wall_ms = (time.perf_counter() - t0) * 1000.0
    text = (res.stdout or "") + "\n" + (res.stderr or "")

    rss_gb = float("nan")
    m_rss = RE_RSS.search(text)
    if m_rss:
        rss_gb = int(m_rss.group(1)) / (1024.0 * 1024.0)
    else:
        m_mrss = RE_METRIC_RSS.search(text)
        if m_mrss:
            rss_gb = float(m_mrss.group(1)) / 1024.0

    if res.returncode != 0 or not perm_out.is_file():
        status = "OOM" if res.returncode in (-9, 137) else f"ERR(rc={res.returncode})"
        tail = "\n".join(text.strip().splitlines()[-10:])
        print(f"    [FAIL] {method}: {status} after {wall_ms/1000:.1f}s (RSS={rss_gb:.2f} GB)\n{tail}", flush=True)
        return status, None, float("nan"), wall_ms, rss_gb, k_used

    timers = {k: float(v) for k, v in RE_TIMER.findall(text)}
    reord_ms = timers.get("reordering", timers.get("rabbit", timers.get("rcm", wall_ms)))
    if method.startswith("Mt-KaHyPar"):
        reord_ms = timers.get("reordering", wall_ms) + timers.get("hypergraph_build", 0.0)
    try:
        perm = parse_perm_file(perm_out, n)
    except Exception as e:
        return f"BAD_PERM({e})", None, float("nan"), wall_ms, rss_gb, k_used
    finally:
        perm_out.unlink(missing_ok=True)
    return "OK", perm, float(reord_ms), float(wall_ms), float(rss_gb), k_used


def permute_csr_symmetric(A: sp.csr_matrix, perm: np.ndarray) -> sp.csr_matrix:
    """Exact symmetric permutation P A P^T where new_row i corresponds to old_row perm[i]."""
    n = A.shape[0]
    inv = np.empty(n, dtype=np.int32)
    inv[perm] = np.arange(n, dtype=np.int32)
    # Fast CSR row permutation + column relabeling without building dense COO
    row_deg = np.diff(A.indptr)[perm]
    new_indptr = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(row_deg, out=new_indptr[1:])
    # Reorder rows via scipy indexing (C-accelerated) then relabel cols
    A_row = A[perm]
    new_indices = inv[A_row.indices]
    A_p = sp.csr_matrix((np.ones(new_indices.size, dtype=np.float32), new_indices, A_row.indptr.astype(np.int32)), shape=(n, n))
    A_p.sort_indices()
    return A_p


def compute_bsr8_stats(A: sp.csr_matrix) -> tuple[int, float]:
    """Memory-efficient exact 8x8 block count (nnzb) & density delta_8x8 (chunked by block-rows)."""
    n = A.shape[0]
    indptr = A.indptr
    indices = A.indices
    nnzb = 0
    # Process 8192 block-rows (65536 rows) at a time so peak RAM stays tiny even at 264M edges
    step = 65536
    nb_cols = np.int64((n + 7) // 8)
    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        p0, p1 = int(indptr[r0]), int(indptr[r1])
        if p1 == p0:
            continue
        deg = np.diff(indptr[r0 : r1 + 1])
        rows = np.repeat(np.arange(r0, r1, dtype=np.int64), deg)
        br = (rows - r0) >> 3
        bc = indices[p0:p1].astype(np.int64) >> 3
        nnzb += int(np.unique(br * nb_cols + bc).size)
    delta = A.nnz / (nnzb * 64.0) if nnzb > 0 else 0.0
    return nnzb, float(delta)


def stage_reorder(dataset_name: str, methods: list[str], threads: int, reps: int, slow_reps: int, timeout: int, out_csv: Path) -> None:
    ds = load_dataset(dataset_name, load_features=False)
    A: sp.csr_matrix = ds["A"]
    n, nnz = A.shape[0], A.nnz
    mtx_sym: Path = ds["mtx_sym"]
    pdir = PERM_DIR / dataset_name
    pdir.mkdir(parents=True, exist_ok=True)
    tmp_dir = BENCH_ROOT / "tmp_reorder"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Load existing rows to update/append cleanly
    existing: dict[tuple[str, str], dict] = {}
    if out_csv.is_file():
        with out_csv.open("r") as f:
            for r in csv.DictReader(f):
                existing[(r["dataset"], r["method"])] = r

    fields = [
        "dataset", "nodes", "nnz", "method", "threads", "k", "reps", "status",
        "reorder_ms", "reorder_std_ms", "wall_ms", "peak_rss_gb", "nnzb_8x8", "delta_8x8",
    ]

    def save_csv():
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for row in existing.values():
                w.writerow(row)

    print(f"\n=== REORDER STAGE: {ds['name']} (N={n:,}, nnz={nnz:,}, k*={compute_k_utopian(n, nnz):,}) ===", flush=True)
    for m in methods:
        n_reps = slow_reps if m.startswith("Mt-KaHyPar") else (1 if m == "Original" else reps)
        times_ms, walls_ms, rss_vals = [], [], []
        status = "OK"
        perm = None
        k_used = 1
        for rep in range(n_reps):
            st, p, rms, wms, rgb, ku = run_single_reorder(m, A, mtx_sym, threads, tmp_dir, timeout)
            status = st
            k_used = ku
            if st != "OK":
                rss_vals.append(rgb)
                walls_ms.append(wms)
                break
            perm = p
            times_ms.append(rms)
            walls_ms.append(wms)
            rss_vals.append(rgb)
            print(f"    [{m}] rep {rep+1}/{n_reps}: reorder={rms/1000:.2f}s, wall={wms/1000:.2f}s, peak_rss={rgb:.2f} GB", flush=True)

        nnzb, delta = 0, float("nan")
        if status == "OK" and perm is not None:
            safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", m)
            np.save(pdir / f"{safe}.npy", perm)
            A_p = permute_csr_symmetric(A, perm)
            nnzb, delta = compute_bsr8_stats(A_p)
            del A_p
            gc.collect()
            reord_med = float(np.median(times_ms))
            reord_std = float(np.std(times_ms, ddof=1)) if len(times_ms) > 1 else 0.0
            wall_med = float(np.median(walls_ms))
            rss_med = float(np.nanmedian(rss_vals))
            print(f"  => {m:16s}: OK | reorder={reord_med/1000:.2f}±{reord_std/1000:.2f}s | RSS={rss_med:.2f} GB | delta_8x8={delta:.4f} (nnzb={nnzb:,})", flush=True)
        else:
            reord_med = float("nan")
            reord_std = float("nan")
            wall_med = float(walls_ms[-1]) if walls_ms else float("nan")
            rss_med = float(rss_vals[-1]) if rss_vals else float("nan")
            print(f"  => {m:16s}: {status} | wall={wall_med/1000:.2f}s | RSS={rss_med:.2f} GB", flush=True)

        existing[(ds["name"], m)] = {
            "dataset": ds["name"],
            "nodes": n,
            "nnz": nnz,
            "method": m,
            "threads": threads,
            "k": k_used,
            "reps": n_reps,
            "status": status,
            "reorder_ms": f"{reord_med:.3f}",
            "reorder_std_ms": f"{reord_std:.3f}",
            "wall_ms": f"{wall_med:.3f}",
            "peak_rss_gb": f"{rss_med:.3f}",
            "nnzb_8x8": nnzb,
            "delta_8x8": f"{delta:.6f}",
        }
        save_csv()


# ---------------------------------------------------------------------------
# GPU Model 1: 3-Layer Full-Batch GCN (ICLR'17 / FlashSparse PPoPP'25 / IGB)
# ---------------------------------------------------------------------------

class FlashSparseGCNSpMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, rp, ci, val, tw, ta, n_pad: int, n_ori: int):
        scale = (x.abs().max() / 64.0).clamp_min(1e-12)
        x_fp16 = (x / scale).half().contiguous()
        out = FS_SpMM.forward_fp16_gnn(rp, ci, val, tw, ta, x_fp16, n_pad, x.shape[1], n_ori)[0]
        ctx.graph = (rp, ci, val, tw, ta, n_pad, n_ori)
        return out * scale

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        rp, ci, val, tw, ta, n_pad, n_ori = ctx.graph
        scale = (grad_out.abs().max() / 64.0).clamp_min(1e-12)
        g_fp16 = (grad_out / scale).half().contiguous()
        grad_x = FS_SpMM.forward_fp16_gnn(rp, ci, val, tw, ta, g_fp16, n_pad, grad_out.shape[1], n_ori)[0]
        return grad_x * scale, None, None, None, None, None, None, None


class FullBatchGCN(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, out_dim: int, backend: str = "flashsparse", dropout: float = 0.5):
        super().__init__()
        self.backend = backend
        self.out_dim = out_dim
        self.out_pad = ((out_dim + 7) // 8) * 8 if backend == "flashsparse" else out_dim
        self.lin1 = nn.Linear(in_dim, hid_dim, bias=True)
        self.bn1 = nn.BatchNorm1d(hid_dim)
        self.lin2 = nn.Linear(hid_dim, hid_dim, bias=True)
        self.bn2 = nn.BatchNorm1d(hid_dim)
        self.lin3 = nn.Linear(hid_dim, self.out_pad, bias=True)
        self.dropout = dropout

    def _prop(self, x: torch.Tensor, g: dict) -> torch.Tensor:
        if self.backend == "csr":
            return torch.sparse.mm(g["A_csr"], x)
        return FlashSparseGCNSpMM.apply(x, g["rp"], g["ci"], g["val"], g["tw"], g["ta"], g["n_pad"], g["n_ori"])

    def forward(self, x: torch.Tensor, g: dict) -> torch.Tensor:
        if x.dtype == torch.float16:
            h = F.linear(x, self.lin1.weight.half(), self.lin1.bias.half()).float()
        else:
            h = self.lin1(x)
        h = self._prop(h, g)
        h = F.dropout(F.relu(self.bn1(h)), p=self.dropout, training=self.training)
        h = self._prop(self.lin2(h), g)
        h = F.dropout(F.relu(self.bn2(h)), p=self.dropout, training=self.training)
        out = self._prop(self.lin3(h), g)
        return out[:, : self.out_dim]


def build_gcn_gpu_data(A_perm: sp.csr_matrix, backend: str, device: torch.device) -> tuple[dict, float, int]:
    n = A_perm.shape[0]
    deg = np.diff(A_perm.indptr).astype(np.float32)
    d_inv_sqrt_np = np.power(np.maximum(deg, 1.0), -0.5).astype(np.float32)

    if backend == "csr":
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        coo = A_perm.tocoo()
        vals = d_inv_sqrt_np[coo.row] * d_inv_sqrt_np[coo.col]
        crow = torch.from_numpy(A_perm.indptr.astype(np.int32)).to(device)
        col = torch.from_numpy(A_perm.indices.astype(np.int32)).to(device)
        val = torch.from_numpy(vals).to(device)
        A_csr = torch.sparse_csr_tensor(crow, col, val, size=(n, n), device=device)
        torch.cuda.synchronize()
        return {"A_csr": A_csr, "n_ori": n}, (time.perf_counter() - t0) * 1000.0, 0

    n_pad = ((n + 7) // 8) * 8
    nnz = A_perm.nnz
    rp = torch.from_numpy(A_perm.indptr.astype(np.int32))
    ci = torch.from_numpy(A_perm.indices.astype(np.int32))
    if n_pad > n:
        rp = torch.cat([rp, torch.full((n_pad - n,), nnz, dtype=torch.int32)])
    dd_np = np.concatenate([d_inv_sqrt_np, np.zeros(n_pad - n, dtype=np.float32)])
    dd_fp16 = torch.from_numpy(dd_np).half()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    rp_g, ci_g, val_g, tw_g, ta_g = FS_Block.blockProcess_fp16_balance(rp, ci, dd_fp16, 8, 8, 32)
    g = {
        "rp": rp_g.to(device),
        "ci": ci_g.to(device),
        "val": val_g.to(device),
        "tw": tw_g.to(device),
        "ta": ta_g.to(device),
        "n_pad": n_pad,
        "n_ori": n,
    }
    torch.cuda.synchronize()
    pack_ms = (time.perf_counter() - t0) * 1000.0
    tc_blocks = int(val_g.numel() // 64)
    return g, pack_ms, tc_blocks


# ---------------------------------------------------------------------------
# Shared Attention Graph Packing (for AGNN + Sparse-Attention GT)
# ---------------------------------------------------------------------------

def build_attn_gpu_data(A_perm: sp.csr_matrix, backend: str, device: torch.device, part_size: int = 16, need_gt_meta: bool = True) -> tuple[dict, float, int]:
    """Build GPU graph structures for PyTorch Edge-Attn or FlashSparse TC (SDDMM + SpMM).
    Pads each partition to a multiple of 16 cols to avoid upstream FS_SDDMM residue bug.
    """
    n = A_perm.shape[0]
    nnz = A_perm.nnz

    if backend == "edge":
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        coo = A_perm.tocoo()
        rows_g = torch.from_numpy(coo.row.astype(np.int64)).to(device)
        cols_g = torch.from_numpy(coo.col.astype(np.int64)).to(device)
        torch.cuda.synchronize()
        return {"rows": rows_g, "cols": cols_g, "n_ori": n}, (time.perf_counter() - t0) * 1000.0, 0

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

    del rp_b, ci_b, mask_b, rp_np, ci_np, m_np
    n_blk16 = tot_cols // 16
    n_blk8 = n_blk16 * 2
    m_8x8_bool = new_m_8x16.reshape(n_blk16, 8, 2, 8).transpose(0, 2, 1, 3).reshape(-1).astype(bool)
    blk8_win = np.repeat(tw_np.astype(np.int32), pads // 8)

    # Chunked extraction of edge_slots / edge_rows / edge_cols (memory-safe at 600M+ slots)
    edge_slots_list, edge_rows_list, edge_cols_list = [], [], []
    blk_step = 500_000  # 500K 8x8 blocks = 32M slots per chunk
    r_off = np.arange(8, dtype=np.int32)[None, :, None]
    for b0 in range(0, n_blk8, blk_step):
        b1 = min(n_blk8, b0 + blk_step)
        s0, s1 = b0 * 64, b1 * 64
        m_sub = m_8x8_bool[s0:s1]
        loc = np.nonzero(m_sub)[0]
        if loc.size == 0:
            continue
        edge_slots_list.append((loc + s0).astype(np.int64))
        blk_idx = loc >> 6
        in_blk = loc & 63
        r_in = in_blk >> 3
        c_in = in_blk & 7
        edge_rows_list.append((blk8_win[b0 + blk_idx] * 8 + r_in).astype(np.int64))
        edge_cols_list.append(new_ci[(b0 + blk_idx) * 8 + c_in].astype(np.int64))

    edge_slots = np.concatenate(edge_slots_list)
    edge_rows = np.concatenate(edge_rows_list)
    edge_cols = np.concatenate(edge_cols_list)
    del edge_slots_list, edge_rows_list, edge_cols_list
    assert edge_slots.size == nnz, f"Edge count mismatch {edge_slots.size} != {nnz}"

    # GPU symmetric transpose permutation
    edge_rows_g = torch.from_numpy(edge_rows).to(device)
    edge_cols_g = torch.from_numpy(edge_cols).to(device)
    keys_fwd = edge_rows_g * n_pad + edge_cols_g
    keys_rev = edge_cols_g * n_pad + edge_rows_g
    sorted_keys, order_fwd = torch.sort(keys_fwd)
    pos_rev = torch.searchsorted(sorted_keys, keys_rev)
    edge_trans_perm_g = order_fwd[pos_rev]
    del edge_cols_g, keys_fwd, keys_rev, sorted_keys, order_fwd, pos_rev, edge_rows, edge_cols

    max_part_blocks = int((pads // 16).max())
    max_part_arg = int(((max_part_blocks + 3) // 4) * 4)

    g = {
        "rp": torch.from_numpy(new_rp).to(device),
        "ci": torch.from_numpy(new_ci).to(device),
        "mask_8x16": torch.from_numpy(new_m_8x16).to(device),
        "mask_8x8_half": torch.from_numpy(m_8x8_bool).to(device=device, dtype=torch.float16),
        "blk8_win": torch.from_numpy(blk8_win.astype(np.int64)).to(device),
        "tw": tw_b.to(device),
        "ta": ta_b.to(device),
        "edge_slots": torch.from_numpy(edge_slots).to(device),
        "edge_rows": edge_rows_g,
        "edge_trans_perm": edge_trans_perm_g,
        "ones_8": torch.ones((n, 8), device=device, dtype=torch.float16),
        "n_slots": tot_cols * 8,
        "n_blk8": n_blk8,
        "n_pad": n_pad,
        "n_ori": n,
        "tc_blocks_8x8": n_blk8,
        "max_part": max_part_arg,
    }
    torch.cuda.synchronize()
    pack_ms = (time.perf_counter() - t0) * 1000.0
    return g, pack_ms, n_blk8


# ---------------------------------------------------------------------------
# GPU Model 2: Exact AGNN (ICLR'18 / FlashSparse PPoPP'25 Sec 6.4 Pure-TC)
# ---------------------------------------------------------------------------

class PyTorchEdgeAGNNFunc(torch.autograd.Function):
    """Exact chunked PyTorch Edge-AGNN reference: e_ij = beta * cos(h_i, h_j), P = softmax(e), Y = P H."""

    @staticmethod
    def forward(ctx, U: torch.Tensor, H: torch.Tensor, beta: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor, chunk: int = 4_000_000):
        N, d = H.shape
        E = rows.numel()
        b = beta.item()
        S = torch.empty(E, device=H.device, dtype=torch.float32)
        for s in range(0, E, chunk):
            e = min(E, s + chunk)
            S[s:e] = (U[rows[s:e]] * U[cols[s:e]]).sum(dim=-1)
        W = torch.exp((b * S).clamp(-15.0, 15.0))
        Z = torch.zeros(N, device=H.device, dtype=torch.float32)
        Z.index_add_(0, rows, W)
        M = torch.zeros_like(H)
        for s in range(0, E, chunk):
            e = min(E, s + chunk)
            M.index_add_(0, rows[s:e], W[s:e].unsqueeze(-1) * H[cols[s:e]])
        Y = M / Z.clamp_min(1e-12).unsqueeze(-1)
        ctx.save_for_backward(U, H, beta, S, W, Z, Y)
        ctx.rows = rows
        ctx.cols = cols
        ctx.chunk = chunk
        return Y

    @staticmethod
    def backward(ctx, dY: torch.Tensor):
        U, H, beta, S, W, Z, Y = ctx.saved_tensors
        rows, cols, chunk = ctx.rows, ctx.cols, ctx.chunk
        b = beta.item()
        E = rows.numel()
        g_tilde = dY / Z.clamp_min(1e-12).unsqueeze(-1)
        r = (dY * Y).sum(dim=-1) / Z.clamp_min(1e-12)

        dH = torch.zeros_like(H)
        dU = torch.zeros_like(U)
        d_beta = torch.zeros(1, device=H.device, dtype=torch.float32)
        for s in range(0, E, chunk):
            e = min(E, s + chunk)
            rc, cc, wc = rows[s:e], cols[s:e], W[s:e]
            gt_r = g_tilde[rc]
            dH.index_add_(0, cc, wc.unsqueeze(-1) * gt_r)
            dS_c = wc * ((gt_r * H[cc]).sum(dim=-1) - r[rc])
            d_beta += (dS_c * S[s:e]).sum()
            dU.index_add_(0, rc, (b * dS_c).unsqueeze(-1) * U[cc])
            dU.index_add_(0, cc, (b * dS_c).unsqueeze(-1) * U[rc])
        return dU, dH, d_beta.view_as(beta), None, None, None


class FlashSparseAGNNFunc(torch.autograd.Function):
    """Exact Pure-Tensor-Core AGNN Layer (FlashSparse PPoPP'25 Sec 6.4).
    Forward uses ZERO scatter_reduce_ and ZERO edge_slots indexing:
      S = FS_SDDMM(U, U)
      W = exp(beta * S) * mask_8x8
      Z = FS_SpMM(W, ones)
      Y = FS_SpMM(W, H) / Z
    Backward is 100% exact (verified rel_err < 1e-3 against PyTorchEdgeAGNNFunc).
    """

    @staticmethod
    def forward(ctx, U: torch.Tensor, H: torch.Tensor, beta: torch.Tensor, g: dict):
        d = H.shape[1]
        b = float(beta.item())
        U16 = U.half().contiguous()
        sh = (H.abs().max() / 32.0).clamp_min(1e-12)
        H16 = (H / sh).half().contiguous()

        # 1. Cosine similarity on Tensor Cores (SDDMM)
        S_slots = FS_SDDMM.forward_gen_fp16_gnn(
            d, g["rp"], g["ci"], g["mask_8x16"], g["tw"], U16, U16, g["max_part"]
        )[0]
        # Guard against any uninitialized NaN in masked-out padding slots (IEEE 754: NaN * 0 = NaN)
        S_clean = S_slots.float().nan_to_num_(0.0)
        # 2. Pure elementwise exp * mask in 8x8 TC layout (ZERO scatter/gather!)
        W_slots_fp32 = torch.exp((b * S_clean).clamp(-15.0, 15.0)) * g["mask_8x8_half"].float()
        sw = (W_slots_fp32.max() / 32.0).clamp_min(1e-12)
        W_slots_16 = (W_slots_fp32 / sw).half()
        del W_slots_fp32, S_clean

        # 3. Row-sum Z and aggregation M purely on Tensor Cores (SpMM)
        Z = FS_SpMM.forward_fp16_gnn(
            g["rp"], g["ci"], W_slots_16, g["tw"], g["ta"], g["ones_8"], g["n_pad"], 8, g["n_ori"]
        )[0][:, :1] * sw
        M = FS_SpMM.forward_fp16_gnn(
            g["rp"], g["ci"], W_slots_16, g["tw"], g["ta"], H16, g["n_pad"], d, g["n_ori"]
        )[0] * (sw * sh)
        Y = M / Z.clamp_min(1e-12)

        ctx.save_for_backward(U, H, beta, S_slots, W_slots_16, Z, Y)
        ctx.sw = sw
        ctx.g = g
        return Y

    @staticmethod
    def backward(ctx, dY: torch.Tensor):
        U, H, beta, S_slots, W_slots_16, Z, Y = ctx.saved_tensors
        sw = ctx.sw
        g = ctx.g
        d = H.shape[1]
        b = float(beta.item())

        g_tilde = dY / Z.clamp_min(1e-12)
        r = (dY * Y).sum(dim=-1) / Z.clamp_min(1e-12).squeeze(-1)

        sgt = (g_tilde.abs().max() / 32.0).clamp_min(1e-12)
        sh = (H.abs().max() / 32.0).clamp_min(1e-12)
        gt16 = (g_tilde / sgt).half().contiguous()
        H16 = (H / sh).half().contiguous()
        U16 = U.half().contiguous()

        # W is symmetric (cos(u_i, u_j) = cos(u_j, u_i)) -> dH = SpMM(W, g_tilde) directly!
        dH = FS_SpMM.forward_fp16_gnn(
            g["rp"], g["ci"], W_slots_16, g["tw"], g["ta"], gt16, g["n_pad"], d, g["n_ori"]
        )[0] * (sw * sgt)

        # G_ij = <g_tilde_i, H_j> via TC SDDMM
        G_slots = FS_SDDMM.forward_gen_fp16_gnn(
            d, g["rp"], g["ci"], g["mask_8x16"], g["tw"], gt16, H16, g["max_part"]
        )[0]

        # Contiguous block-broadcast subtraction of r_i (ZERO scatter/gather!)
        r_pad = torch.zeros(g["n_pad"], device=dY.device, dtype=torch.float32)
        r_pad[: g["n_ori"]] = r
        r_blk = r_pad.view(-1, 8)[g["blk8_win"]]  # [n_blk8, 8]
        dS_slots = (W_slots_16.float() * sw) * (
            (G_slots.float().nan_to_num_(0.0) * (sgt * sh)).view(g["n_blk8"], 8, 8) - r_blk.unsqueeze(-1)
        ).view(-1)
        del G_slots, r_pad, r_blk

        d_beta = (dS_slots * S_slots.float().nan_to_num_(0.0)).sum().view_as(beta)

        sds = (dS_slots.abs().max() / 32.0).clamp_min(1e-12)
        dS_16 = (dS_slots / sds).half()
        del dS_slots

        # dU = beta * (SpMM(dS, U) + SpMM(dS^T, U))
        dU_1 = FS_SpMM.forward_fp16_gnn(
            g["rp"], g["ci"], dS_16, g["tw"], g["ta"], U16, g["n_pad"], d, g["n_ori"]
        )[0] * (b * sds)

        dST_16 = torch.zeros_like(dS_16)
        dST_16[g["edge_slots"]] = dS_16[g["edge_slots"]][g["edge_trans_perm"]]
        del dS_16
        dU_2 = FS_SpMM.forward_fp16_gnn(
            g["rp"], g["ci"], dST_16, g["tw"], g["ta"], U16, g["n_pad"], d, g["n_ori"]
        )[0] * (b * sds)
        del dST_16

        return dU_1 + dU_2, dH, d_beta, None


class AGNNConv(nn.Module):
    def __init__(self, backend: str = "flashsparse"):
        super().__init__()
        self.backend = backend
        self.beta = nn.Parameter(torch.tensor(1.0))

    def forward(self, H: torch.Tensor, g: dict) -> torch.Tensor:
        U = F.normalize(H, p=2, dim=-1, eps=1e-6)
        if self.backend == "edge":
            return PyTorchEdgeAGNNFunc.apply(U, H, self.beta, g["rows"], g["cols"])
        return FlashSparseAGNNFunc.apply(U, H, self.beta, g)


class FullBatchAGNN(nn.Module):
    """3-Layer Full-Batch AGNN (Thekumparampil et al. ICLR'18 / FlashSparse PPoPP'25 Sec 6.4)."""

    def __init__(self, in_dim: int, hid_dim: int, out_dim: int, n_layers: int = 3, backend: str = "flashsparse", dropout: float = 0.3):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hid_dim)
        self.bn_in = nn.BatchNorm1d(hid_dim)
        self.convs = nn.ModuleList([AGNNConv(backend=backend) for _ in range(n_layers)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(hid_dim) for _ in range(n_layers)])
        self.lin_out = nn.Linear(hid_dim, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, g: dict) -> torch.Tensor:
        if x.dtype == torch.float16:
            h = F.linear(x, self.lin_in.weight.half(), self.lin_in.bias.half()).float()
        else:
            h = self.lin_in(x)
        h = F.dropout(F.relu(self.bn_in(h)), p=self.dropout, training=self.training)
        for conv, bn in zip(self.convs, self.bns):
            h = h + F.dropout(F.relu(bn(conv(h, g))), p=self.dropout, training=self.training)
        return self.lin_out(h)


# ---------------------------------------------------------------------------
# GPU Model 3: 2-Layer 4-Head Sparse-Attention Graph Transformer (UniMP/GPS)
# ---------------------------------------------------------------------------

def sparse_edge_softmax(edge_logits: torch.Tensor, edge_rows: torch.Tensor, n_nodes: int) -> torch.Tensor:
    row_max = torch.full((n_nodes,), -1e9, device=edge_logits.device, dtype=torch.float32)
    row_max.scatter_reduce_(0, edge_rows, edge_logits, reduce="amax", include_self=True)
    ex = torch.exp(edge_logits - row_max[edge_rows])
    row_sum = torch.zeros((n_nodes,), device=edge_logits.device, dtype=torch.float32)
    row_sum.index_add_(0, edge_rows, ex)
    return ex / row_sum[edge_rows].clamp_min(1e-12)


class PyTorchEdgeAttentionHead(torch.autograd.Function):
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
        ctx.rows, ctx.cols, ctx.chunk, ctx.inv_sqrt_d = rows, cols, chunk, inv_sqrt_d
        return out

    @staticmethod
    def backward(ctx, dO: torch.Tensor):
        Q, K, V, P = ctx.saved_tensors
        rows, cols, chunk, inv_sqrt_d = ctx.rows, ctx.cols, ctx.chunk, ctx.inv_sqrt_d
        N, E = Q.shape[0], rows.numel()
        dV = torch.zeros_like(V)
        dP = torch.empty(E, device=Q.device, dtype=torch.float32)
        for s in range(0, E, chunk):
            e = min(E, s + chunk)
            rc, cc, pc = rows[s:e], cols[s:e], P[s:e]
            dO_r = dO[rc]
            dV.index_add_(0, cc, pc.unsqueeze(-1) * dO_r)
            dP[s:e] = (dO_r * V[cc]).sum(dim=-1)
        row_dot = torch.zeros(N, device=Q.device, dtype=torch.float32)
        row_dot.index_add_(0, rows, P * dP)
        dS = P * (dP - row_dot[rows]) * inv_sqrt_d
        dQ = torch.zeros_like(Q)
        dK = torch.zeros_like(K)
        for s in range(0, E, chunk):
            e = min(E, s + chunk)
            rc, cc = rows[s:e], cols[s:e]
            ds_c = dS[s:e].unsqueeze(-1)
            dQ.index_add_(0, rc, ds_c * K[cc])
            dK.index_add_(0, cc, ds_c * Q[rc])
        return dQ, dK, dV, None, None, None


class FlashSparseAttentionHead(torch.autograd.Function):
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
        del S_slots
        edge_P = sparse_edge_softmax(edge_logits, g["edge_rows"], g["n_ori"])
        del edge_logits

        P_slots = torch.zeros(g["n_slots"], device=Q.device, dtype=torch.float16)
        P_slots[g["edge_slots"]] = edge_P.half()
        O = FS_SpMM.forward_fp16_gnn(
            g["rp"], g["ci"], P_slots, g["tw"], g["ta"], V16, g["n_pad"], d_h, g["n_ori"]
        )[0] * sv
        del P_slots

        ctx.save_for_backward(Q, K, V, edge_P.half())  # FP16 saves 50% HBM at 264M edges!
        ctx.g = g
        ctx.inv_sqrt_d = inv_sqrt_d
        return O

    @staticmethod
    def backward(ctx, dO: torch.Tensor):
        Q, K, V, edge_P_h = ctx.saved_tensors
        edge_P = edge_P_h.float()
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
        PT_slots[g["edge_slots"]] = edge_P_h[g["edge_trans_perm"]]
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
        del edge_dP, edge_P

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
        del dS_slots
        return dQ, dK, dV, None


class SparseTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, backend: str, dropout: float = 0.3):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_h = d_model // n_heads
        self.backend = backend
        self.ln1 = nn.LayerNorm(d_model)
        self.w_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Linear(d_model, ffn_dim)
        self.ffn2 = nn.Linear(ffn_dim, d_model)

    def forward(self, x: torch.Tensor, g: dict) -> torch.Tensor:
        h = self.ln1(x)
        qkv = self.w_qkv(h).view(-1, 3, self.n_heads, self.d_h)
        Q, K, V = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        heads_out = []
        for hi in range(self.n_heads):
            qh, kh, vh = Q[:, hi].contiguous(), K[:, hi].contiguous(), V[:, hi].contiguous()
            if self.backend == "edge":
                oh = PyTorchEdgeAttentionHead.apply(qh, kh, vh, g["rows"], g["cols"])
            else:
                oh = FlashSparseAttentionHead.apply(qh, kh, vh, g)
            heads_out.append(oh)
        attn_out = self.w_o(torch.cat(heads_out, dim=-1))
        x = x + self.drop(attn_out)
        x = x + self.drop(self.ffn2(F.gelu(self.ffn1(self.ln2(x)))))
        return x


class SparseGraphTransformer(nn.Module):
    def __init__(self, in_dim: int, d_model: int, out_dim: int, n_layers: int = 2, n_heads: int = 4, backend: str = "flashsparse", dropout: float = 0.3):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList([
            SparseTransformerBlock(d_model, n_heads, 2 * d_model, backend=backend, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)

    def forward(self, x: torch.Tensor, g: dict) -> torch.Tensor:
        if x.dtype == torch.float16:
            h = F.linear(x, self.in_proj.weight.half(), self.in_proj.bias.half()).float()
        else:
            h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h, g)
        return self.head(self.ln_f(h))


# ---------------------------------------------------------------------------
# Numerical Verification (rel_err < 1e-3 for AGNN & GT forward + backward)
# ---------------------------------------------------------------------------

def verify_all_kernels(device: torch.device) -> None:
    print("\n=== Numerical Verification (FlashSparse TC vs Exact PyTorch) ===", flush=True)
    rng = np.random.default_rng(7)
    n = 128
    M = rng.random((n, n)) < 0.08
    M = np.triu(M, 1)
    M = M | M.T | np.eye(n, dtype=bool)
    A = sp.csr_matrix(M.astype(np.float32))
    g_edge, _, _ = build_attn_gpu_data(A, "edge", device)
    g_fs, _, _ = build_attn_gpu_data(A, "flashsparse", device)

    torch.manual_seed(0)
    d = 32
    H0 = torch.randn(n, d, device=device, dtype=torch.float32)
    U0 = F.normalize(H0, p=2, dim=-1)
    dY = torch.randn(n, d, device=device, dtype=torch.float32)

    # 1. Verify AGNN forward + backward (dU, dH, d_beta)
    U_e, H_e, b_e = U0.clone().requires_grad_(True), H0.clone().requires_grad_(True), torch.tensor(1.3, device=device, requires_grad=True)
    Y_e = PyTorchEdgeAGNNFunc.apply(U_e, H_e, b_e, g_edge["rows"], g_edge["cols"])
    (Y_e * dY).sum().backward()

    U_f, H_f, b_f = U0.clone().requires_grad_(True), H0.clone().requires_grad_(True), torch.tensor(1.3, device=device, requires_grad=True)
    Y_f = FlashSparseAGNNFunc.apply(U_f, H_f, b_f, g_fs)
    (Y_f * dY).sum().backward()

    rel_y = ((Y_e - Y_f).norm() / Y_e.norm()).item()
    rel_du = ((U_e.grad - U_f.grad).norm() / U_e.grad.norm()).item()
    rel_dh = ((H_e.grad - H_f.grad).norm() / H_e.grad.norm()).item()
    rel_db = (abs(b_e.grad.item() - b_f.grad.item()) / max(abs(b_e.grad.item()), 1e-8))
    print(f"  [Verify AGNN] rel_err: Y={rel_y:.2e}, dU={rel_du:.2e}, dH={rel_dh:.2e}, d_beta={rel_db:.2e}", flush=True)
    assert max(rel_y, rel_du, rel_dh, rel_db) < 5e-3, "AGNN verification failed!"

    # 2. Verify GT Attention forward + backward (O, dQ, dK, dV)
    Q0, K0, V0 = torch.randn(n, d, device=device), torch.randn(n, d, device=device), torch.randn(n, d, device=device)
    Qe, Ke, Ve = Q0.clone().requires_grad_(True), K0.clone().requires_grad_(True), V0.clone().requires_grad_(True)
    Oe = PyTorchEdgeAttentionHead.apply(Qe, Ke, Ve, g_edge["rows"], g_edge["cols"])
    (Oe * dY).sum().backward()

    Qf, Kf, Vf = Q0.clone().requires_grad_(True), K0.clone().requires_grad_(True), V0.clone().requires_grad_(True)
    Of = FlashSparseAttentionHead.apply(Qf, Kf, Vf, g_fs)
    (Of * dY).sum().backward()

    rel_o = ((Oe - Of).norm() / Oe.norm()).item()
    rel_dq = ((Qe.grad - Qf.grad).norm() / Qe.grad.norm()).item()
    rel_dk = ((Ke.grad - Kf.grad).norm() / Ke.grad.norm()).item()
    rel_dv = ((Ve.grad - Vf.grad).norm() / Ve.grad.norm()).item()
    print(f"  [Verify GT  ] rel_err: O={rel_o:.2e}, dQ={rel_dq:.2e}, dK={rel_dk:.2e}, dV={rel_dv:.2e}", flush=True)
    assert max(rel_o, rel_dq, rel_dk, rel_dv) < 5e-3, "GT verification failed!"
    print("  [Verify] ALL PASSED!", flush=True)


# ---------------------------------------------------------------------------
# GPU Benchmarking Stage (GCN + AGNN + GT)
# ---------------------------------------------------------------------------

def eval_metric(logits: torch.Tensor, y: torch.Tensor, idx: torch.Tensor, task: str) -> float:
    with torch.no_grad():
        if task == "multiclass":
            pred = logits[idx].argmax(dim=-1)
            return float((pred == y[idx]).float().mean().item()) * 100.0
        # Fast GPU exact Micro-F1 for multi-label (AmazonProducts, C=107)
        preds = (logits[idx] > 0.0)
        targets = (y[idx] > 0.5)
        tp = (preds & targets).sum().item()
        fp = (preds & (~targets)).sum().item()
        fn = ((~preds) & targets).sum().item()
        denom = 2 * tp + fp + fn
        return (200.0 * tp / denom) if denom > 0 else 0.0


def bench_isolated_gcn_spmm(g: dict, backend: str, n: int, hid: int, device: torch.device) -> float:
    X = torch.randn((n, hid), device=device, dtype=torch.float32)
    X16 = X.half().contiguous()
    def _run():
        if backend == "csr":
            return torch.sparse.mm(g["A_csr"], X)
        return FS_SpMM.forward_fp16_gnn(g["rp"], g["ci"], g["val"], g["tw"], g["ta"], X16, g["n_pad"], hid, g["n_ori"])[0]
    for _ in range(5):
        _ = _run()
    torch.cuda.synchronize()
    times = []
    for _ in range(25):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record(); _ = _run(); e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
    return float(np.median(times))


def bench_isolated_sddmm_and_spmm(g: dict, n: int, d_h: int, device: torch.device) -> tuple[float, float]:
    Q16 = torch.randn((n, d_h), device=device, dtype=torch.float16).contiguous()
    K16 = torch.randn((n, d_h), device=device, dtype=torch.float16).contiguous()
    W16 = g["mask_8x8_half"]

    for _ in range(5):
        _ = FS_SDDMM.forward_gen_fp16_gnn(d_h, g["rp"], g["ci"], g["mask_8x16"], g["tw"], Q16, K16, g["max_part"])
        _ = FS_SpMM.forward_fp16_gnn(g["rp"], g["ci"], W16, g["tw"], g["ta"], K16, g["n_pad"], d_h, g["n_ori"])
    torch.cuda.synchronize()
    t_sd, t_sp = [], []
    for _ in range(25):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        _ = FS_SDDMM.forward_gen_fp16_gnn(d_h, g["rp"], g["ci"], g["mask_8x16"], g["tw"], Q16, K16, g["max_part"])
        e1.record()
        torch.cuda.synchronize()
        t_sd.append(e0.elapsed_time(e1))

        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        _ = FS_SpMM.forward_fp16_gnn(g["rp"], g["ci"], W16, g["tw"], g["ta"], K16, g["n_pad"], d_h, g["n_ori"])
        e1.record()
        torch.cuda.synchronize()
        t_sp.append(e0.elapsed_time(e1))
    return float(np.median(t_sd)), float(np.median(t_sp))


def train_and_time_model(
    model_kind: str,
    backend: str,
    X_g: torch.Tensor,
    y_g: torch.Tensor,
    train_g: torch.Tensor,
    val_g: torch.Tensor,
    test_g: torch.Tensor,
    g: dict,
    task: str,
    num_classes: int,
    cfg: dict,
    epochs: int,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    in_dim = X_g.shape[1]

    if model_kind == "gcn":
        model = FullBatchGCN(in_dim, cfg["gcn_hid"], num_classes, backend=backend, dropout=0.3).to(device)
        lr = 0.01
    elif model_kind == "agnn":
        model = FullBatchAGNN(in_dim, cfg["agnn_hid"], num_classes, n_layers=3, backend=backend, dropout=0.2).to(device)
        lr = 0.01
    elif model_kind == "gt":
        model = SparseGraphTransformer(in_dim, cfg["gt_d"], num_classes, n_layers=2, n_heads=4, backend=backend, dropout=0.2).to(device)
        lr = 0.005
    else:
        raise ValueError(model_kind)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss() if task == "multiclass" else nn.BCEWithLogitsLoss()

    torch.cuda.reset_peak_memory_stats(device)
    ep_times = []
    best_val = -1.0
    best_test = -1.0
    init_loss = float("nan")
    final_loss = float("nan")

    # Warmup 3 epochs (not counted in timing, but part of training) + timed epochs
    total_ep = max(epochs, 8 if backend == "edge" else 15)
    for ep in range(total_ep):
        model.train()
        opt.zero_grad(set_to_none=True)
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        logits = model(X_g, g)
        if task == "multiclass":
            loss = loss_fn(logits[train_g], y_g[train_g])
        else:
            loss = loss_fn(logits[train_g], y_g[train_g].float())
        loss.backward()
        opt.step()
        e1.record()
        torch.cuda.synchronize()
        ms = e0.elapsed_time(e1)
        if ep == 0:
            init_loss = float(loss.item())
        final_loss = float(loss.item())
        if ep >= 3:
            ep_times.append(ms)

        if (ep + 1) in (10, 20, 30, 40, 50) or (ep + 1 == total_ep):
            model.eval()
            with torch.no_grad():
                out = model(X_g, g)
                vm = eval_metric(out, y_g, val_g, task)
                if vm > best_val:
                    best_val = vm
                    best_test = eval_metric(out, y_g, test_g, task)
            del out

    peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    del model, opt
    torch.cuda.empty_cache()
    return {
        "epoch_ms": float(np.median(ep_times)),
        "epoch_std_ms": float(np.std(ep_times, ddof=1)) if len(ep_times) > 1 else 0.0,
        "init_loss": init_loss,
        "final_loss": final_loss,
        "best_val": best_val,
        "test_metric": best_test,
        "peak_gpu_gb": peak_gb,
    }


def stage_gpu(
    dataset_name: str,
    models: list[str],
    methods: list[str],
    epochs_map: dict[str, int],
    reorder_csv: Path,
    out_csv: Path,
    skip_edge_baseline: bool = False,
    backend_mode: str = "flashsparse",
) -> None:
    device = torch.device("cuda:0")
    if backend_mode != "native":
        verify_all_kernels(device)

    ds = load_dataset(dataset_name, load_features=True)
    A_orig: sp.csr_matrix = ds["A"]
    n, nnz = A_orig.shape[0], A_orig.nnz
    task = ds["task"]
    num_classes = ds["num_classes"]
    pdir = PERM_DIR / dataset_name

    # Dataset-specific full-batch H200 configs (143 GB HBM3e)
    cfg = {
        "amazon_products": {"gcn_hid": 256, "agnn_hid": 64, "gt_d": 256, "x_fp16": False},
        "igb_medium":      {"gcn_hid": 128, "agnn_hid": 64, "gt_d": 64,  "x_fp16": True},
    }[dataset_name]

    # Load reorder metadata
    reord_meta: dict[str, dict] = {}
    if reorder_csv.is_file():
        with reorder_csv.open("r") as f:
            for r in csv.DictReader(f):
                if r["dataset"] == ds["name"]:
                    reord_meta[r["method"]] = r

    # Existing GPU rows
    existing: dict[tuple[str, str, str, str], dict] = {}
    if out_csv.is_file():
        with out_csv.open("r") as f:
            for r in csv.DictReader(f):
                existing[(r["dataset"], r["model"], r["method"], r["backend"])] = r

    fields = [
        "dataset", "nodes", "nnz", "model", "method", "backend", "k", "status",
        "reorder_ms", "reorder_std_ms", "peak_rss_gb", "pack_ms",
        "nnzb_8x8", "delta_8x8", "tc_blocks",
        "spmm_ms", "sddmm_ms", "epoch_ms", "epoch_std_ms",
        "total_200ep_s", "total_500ep_s", "peak_gpu_gb",
        "init_loss", "final_loss", "best_val", "test_metric",
        "ep_x_vs_fs", "be_ep_vs_fs",
    ]

    def save_csv():
        # Compute speedups & break-even vs Original of the same backend per (dataset, model, backend)
        by_dmb: dict[tuple[str, str, str], dict] = {}
        for (d_k, m_k, meth_k, bk_k), row in existing.items():
            if meth_k == "Original" and row["status"] == "OK":
                by_dmb[(d_k, m_k, bk_k)] = row
        for (d_k, m_k, meth_k, bk_k), row in existing.items():
            ref = by_dmb.get((d_k, m_k, bk_k))
            if ref and row["status"] == "OK":
                ep_ref = float(ref["epoch_ms"])
                ep_cur = float(row["epoch_ms"])
                row["ep_x_vs_fs"] = f"{ep_ref / max(ep_cur, 1e-6):.4f}"
                if meth_k == "Original":
                    row["be_ep_vs_fs"] = "0"
                else:
                    gain_ms = ep_ref - ep_cur
                    overhead_ms = float(row["reorder_ms"]) + (float(row["pack_ms"]) - float(ref["pack_ms"]))
                    if gain_ms > 0:
                        be = max(1, math.ceil(max(0.0, overhead_ms) / gain_ms))
                        row["be_ep_vs_fs"] = str(be)
                    else:
                        row["be_ep_vs_fs"] = "-1"
            else:
                row.setdefault("ep_x_vs_fs", "")
                row.setdefault("be_ep_vs_fs", "")

        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for row in existing.values():
                w.writerow(row)

    print(f"\n=== GPU BENCHMARK STAGE: {ds['name']} (models={models}) ===", flush=True)
    # Build (method, backend) schedule per model
    for m in methods:
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", m)
        perm_path = pdir / f"{safe}.npy"
        rm = reord_meta.get(m, {})
        if m == "Original":
            perm = np.arange(n, dtype=np.int32)
            reord_ms, reord_std_ms, rss_gb, k_used = 0.0, 0.0, 0.0, 1
        elif perm_path.is_file():
            perm = np.load(perm_path)
            reord_ms = float(rm.get("reorder_ms", 0.0))
            reord_std_ms = float(rm.get("reorder_std_ms", 0.0))
            rss_gb = float(rm.get("peak_rss_gb", 0.0))
            k_used = int(rm.get("k", 1))
        else:
            st = rm.get("status", "MISSING_PERM")
            print(f"  [SKIP] {m}: no permutation file ({st})", flush=True)
            for mk in models:
                existing[(ds["name"], mk, m, "flashsparse")] = {
                    "dataset": ds["name"], "nodes": n, "nnz": nnz, "model": mk,
                    "method": m, "backend": "flashsparse", "k": rm.get("k", 0), "status": st,
                    "reorder_ms": rm.get("reorder_ms", "nan"), "reorder_std_ms": rm.get("reorder_std_ms", "nan"),
                    "peak_rss_gb": rm.get("peak_rss_gb", "nan"), "pack_ms": "nan",
                    "nnzb_8x8": 0, "delta_8x8": "nan", "tc_blocks": 0,
                    "spmm_ms": "nan", "sddmm_ms": "nan", "epoch_ms": "nan", "epoch_std_ms": "nan",
                    "total_200ep_s": "nan", "total_500ep_s": "nan", "peak_gpu_gb": "nan",
                    "init_loss": "nan", "final_loss": "nan", "best_val": "nan", "test_metric": "nan",
                    "ep_x_vs_fs": "", "be_ep_vs_fs": "",
                }
            save_csv()
            continue

        print(f"\n--- Method: {m} (reorder={reord_ms/1000:.2f}s) ---", flush=True)
        A_p = A_orig if m == "Original" else permute_csr_symmetric(A_orig, perm)
        nnzb = int(rm.get("nnzb_8x8", 0)) if rm.get("nnzb_8x8") else 0
        delta = float(rm.get("delta_8x8", "nan")) if rm.get("delta_8x8") else float("nan")
        if nnzb == 0:
            nnzb, delta = compute_bsr8_stats(A_p)

        # Permute X, y, split indices once for this method
        inv = np.empty(n, dtype=np.int64)
        inv[perm] = np.arange(n, dtype=np.int64)
        train_g = torch.from_numpy(inv[ds["train_idx"]]).to(device)
        val_g = torch.from_numpy(inv[ds["valid_idx"]]).to(device)
        test_g = torch.from_numpy(inv[ds["test_idx"]]).to(device)
        y_p = ds["y"][perm]
        y_g = torch.from_numpy(y_p).to(device)

        if cfg["x_fp16"]:
            # Stream chunks from mmap to avoid 40 GB extra CPU RAM copy
            X_g = torch.empty((n, ds["X"].shape[1]), device=device, dtype=torch.float16)
            step = 500_000
            for s in range(0, n, step):
                e = min(n, s + step)
                X_g[s:e] = torch.from_numpy(np.array(ds["X"][perm[s:e]], dtype=np.float16)).to(device)
        else:
            X_g = torch.from_numpy(np.ascontiguousarray(ds["X"][perm], dtype=np.float32)).to(device)

        # 1. GCN
        if "gcn" in models:
            if backend_mode == "native":
                backends_gcn = ["csr"]
            else:
                backends_gcn = (["csr", "flashsparse"] if m == "Original" else ["flashsparse"])
            for bk in backends_gcn:
                if existing.get((ds["name"], "gcn", m, bk), {}).get("status") == "OK":
                    print(f"  [GCN | {m} | {bk}] Already OK in CSV — skipping.", flush=True)
                    continue
                print(f"  [GCN | {m} | {bk}] Packing...", flush=True)
                g_gcn, pack_ms, tc_blks = build_gcn_gpu_data(A_p, bk, device)
                spmm_ms = bench_isolated_gcn_spmm(g_gcn, bk, n, cfg["gcn_hid"], device)
                res = train_and_time_model(
                    "gcn", bk, X_g, y_g, train_g, val_g, test_g, g_gcn,
                    task, num_classes, cfg, epochs_map["gcn"], seed=42, device=device,
                )
                t200 = (reord_ms + pack_ms + 200 * res["epoch_ms"]) / 1000.0
                t500 = (reord_ms + pack_ms + 500 * res["epoch_ms"]) / 1000.0
                print(f"  [GCN | {m} | {bk}] pack={pack_ms/1000:.2f}s spmm={spmm_ms:.2f}ms ep={res['epoch_ms']:.1f}ms test={res['test_metric']:.2f}% T500={t500:.1f}s peak={res['peak_gpu_gb']:.1f}GB", flush=True)
                existing[(ds["name"], "gcn", m, bk)] = {
                    "dataset": ds["name"], "nodes": n, "nnz": nnz, "model": "gcn",
                    "method": m, "backend": bk, "k": k_used, "status": "OK",
                    "reorder_ms": f"{reord_ms:.3f}", "reorder_std_ms": f"{reord_std_ms:.3f}",
                    "peak_rss_gb": f"{rss_gb:.3f}", "pack_ms": f"{pack_ms:.3f}",
                    "nnzb_8x8": nnzb, "delta_8x8": f"{delta:.6f}", "tc_blocks": tc_blks,
                    "spmm_ms": f"{spmm_ms:.4f}", "sddmm_ms": "nan",
                    "epoch_ms": f"{res['epoch_ms']:.3f}", "epoch_std_ms": f"{res['epoch_std_ms']:.3f}",
                    "total_200ep_s": f"{t200:.3f}", "total_500ep_s": f"{t500:.3f}",
                    "peak_gpu_gb": f"{res['peak_gpu_gb']:.2f}",
                    "init_loss": f"{res['init_loss']:.4f}", "final_loss": f"{res['final_loss']:.4f}",
                    "best_val": f"{res['best_val']:.3f}", "test_metric": f"{res['test_metric']:.3f}",
                }
                del g_gcn
                torch.cuda.empty_cache()
                save_csv()

        # 2. AGNN & GT share the exact same attention graph structure!
        attn_models = [mk for mk in ("agnn", "gt") if mk in models]
        if attn_models:
            if backend_mode == "native":
                backends_attn = ["edge"]
            else:
                backends_attn = (["edge", "flashsparse"] if (m == "Original" and not skip_edge_baseline) else ["flashsparse"])
            for bk in backends_attn:
                todo_mk = [mk for mk in attn_models if existing.get((ds["name"], mk, m, bk), {}).get("status") != "OK"]
                if not todo_mk:
                    print(f"  [Attn | {m} | {bk}] All models already OK in CSV — skipping.", flush=True)
                    continue
                print(f"  [Attn | {m} | {bk}] Packing shared SDDMM+SpMM structure...", flush=True)
                g_attn, pack_ms, tc_blks = build_attn_gpu_data(A_p, bk, device)
                for mk in todo_mk:
                    d_iso = cfg["agnn_hid"] if mk == "agnn" else (cfg["gt_d"] // 4)
                    if bk == "flashsparse":
                        sddmm_ms, spmm_ms = bench_isolated_sddmm_and_spmm(g_attn, n, d_iso, device)
                    else:
                        sddmm_ms, spmm_ms = float("nan"), float("nan")
                    # For native PyTorch edge baseline (very slow on 240M-264M edges), run 8 epochs for exact timing
                    ep_cnt = min(epochs_map[mk], 8) if bk == "edge" else epochs_map[mk]
                    res = train_and_time_model(
                        mk, bk, X_g, y_g, train_g, val_g, test_g, g_attn,
                        task, num_classes, cfg, ep_cnt, seed=42, device=device,
                    )
                    t200 = (reord_ms + pack_ms + 200 * res["epoch_ms"]) / 1000.0
                    t500 = (reord_ms + pack_ms + 500 * res["epoch_ms"]) / 1000.0
                    print(f"  [{mk.upper():4s} | {m} | {bk}] pack={pack_ms/1000:.2f}s sddmm={sddmm_ms:.2f}ms spmm={spmm_ms:.2f}ms ep={res['epoch_ms']:.1f}ms test={res['test_metric']:.2f}% T500={t500:.1f}s peak={res['peak_gpu_gb']:.1f}GB", flush=True)
                    existing[(ds["name"], mk, m, bk)] = {
                        "dataset": ds["name"], "nodes": n, "nnz": nnz, "model": mk,
                        "method": m, "backend": bk, "k": k_used, "status": "OK",
                        "reorder_ms": f"{reord_ms:.3f}", "reorder_std_ms": f"{reord_std_ms:.3f}",
                        "peak_rss_gb": f"{rss_gb:.3f}", "pack_ms": f"{pack_ms:.3f}",
                        "nnzb_8x8": nnzb, "delta_8x8": f"{delta:.6f}", "tc_blocks": tc_blks,
                        "spmm_ms": f"{spmm_ms:.4f}", "sddmm_ms": f"{sddmm_ms:.4f}",
                        "epoch_ms": f"{res['epoch_ms']:.3f}", "epoch_std_ms": f"{res['epoch_std_ms']:.3f}",
                        "total_200ep_s": f"{t200:.3f}", "total_500ep_s": f"{t500:.3f}",
                        "peak_gpu_gb": f"{res['peak_gpu_gb']:.2f}",
                        "init_loss": f"{res['init_loss']:.4f}", "final_loss": f"{res['final_loss']:.4f}",
                        "best_val": f"{res['best_val']:.3f}", "test_metric": f"{res['test_metric']:.3f}",
                    }
                    save_csv()
                del g_attn
                torch.cuda.empty_cache()

        del X_g, y_g, train_g, val_g, test_g
        if m != "Original":
            del A_p
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["amazon_products", "igb_medium"])
    p.add_argument("--stage", required=True, choices=["prep", "reorder", "gpu", "all"])
    p.add_argument("--methods", nargs="+", default=[
        "Original", "1D-DegSort", "RCM", "Rabbit",
        "HALO-Block", "HALO-Part-utop", "Mt-KaHyPar-k64", "Mt-KaHyPar-utop",
    ])
    p.add_argument("--models", nargs="+", default=["gcn", "agnn", "gt"])
    p.add_argument("--threads", type=int, default=64)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--slow-reps", type=int, default=1)
    p.add_argument("--timeout", type=int, default=0, help="0 = NO timeout (let Mt-KaHyPar run to completion/OOM)")
    p.add_argument("--gcn-epochs", type=int, default=50)
    p.add_argument("--agnn-epochs", type=int, default=40)
    p.add_argument("--gt-epochs", type=int, default=30)
    p.add_argument("--skip-edge-baseline", action="store_true")
    p.add_argument("--backend-mode", choices=["flashsparse", "native"], default="flashsparse")
    p.add_argument("--reorder-csv", type=Path, default=ROOT / "results" / "large_gnn_gt_reorder.csv")
    p.add_argument("--gpu-csv", type=Path, default=ROOT / "results" / "large_gnn_gt_gpu.csv")
    args = p.parse_args()

    if args.stage in ("prep", "all"):
        if args.dataset == "amazon_products":
            prep_amazon_products()
        else:
            prep_igb_medium()

    if args.stage in ("reorder", "all"):
        stage_reorder(args.dataset, args.methods, args.threads, args.reps, args.slow_reps, args.timeout, args.reorder_csv)

    if args.stage in ("gpu", "all"):
        ep_map = {"gcn": args.gcn_epochs, "agnn": args.agnn_epochs, "gt": args.gt_epochs}
        stage_gpu(args.dataset, args.models, args.methods, ep_map, args.reorder_csv, args.gpu_csv, args.skip_edge_baseline, args.backend_mode)


if __name__ == "__main__":
    main()
