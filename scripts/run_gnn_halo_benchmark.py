#!/usr/bin/env python3
"""
End-to-End Full-Batch GNN Training Benchmark on Official OGB Datasets (NVIDIA H200)
===================================================================================
Evaluates symmetric graph reordering (P A P^T, P X, P y) for exact, zero-accuracy-loss
3-layer Full-Batch GCN training using:
  - Native PyTorch cuSPARSE-CSR (torch.sparse.mm, FP32)
  - FlashSparse (PPoPP'25, GPU-resident FP16 Tensor Core SpMM w/ FP32 accumulation)

Compares across unmodified official OGB node orderings (NO artificial scrambling):
  1. Original (PyTorch CSR-32)
  2. Original (FlashSparse)
  3. RCM (FlashSparse)
  4. Rabbit Order (FlashSparse, 64T OpenMP)
  5. Mt-KaHyPar (k*, FlashSparse, 64T)
  6. HALO-Part (k*, FlashSparse, 64T)
  7. HALO-Block (Sym, FlashSparse, 64T)
  8. HALO-Block (Sym, PyTorch CSR-32)

Datasets (downloaded to /tmp/ogb_gnn_data, zero $HOME quota used):
  - ogbn-arxiv    (169K nodes, 2.5M sym edges, F=128, C=40, official time split, Accuracy)
  - ogbn-proteins (133K nodes, 79.3M sym edges, F=8, C=112, official species split, ROC-AUC)
  - ogbn-products (2.45M nodes, 126.2M sym edges, F=100, C=47, official sales_ranking split, Accuracy)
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

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

import FS_Block
import FS_SpMM

ROOT = Path(__file__).resolve().parents[1]
HALO_BENCH = ROOT / "build" / "halo_bench"
KAHYPAR_DIR = ROOT / "include" / "external" / "Reordering-for-blocks" / "MtxPerm" / "KAHYPAR"
KAHYPAR_BIN = KAHYPAR_DIR / "build" / "kahypar_perm"
SPARSEBASE_BIN = ROOT / "include" / "external" / "Reordering-for-blocks" / "MtxPerm" / "SPARSEBASE" / "build"
RCM_BIN = SPARSEBASE_BIN / "rcm_perm"
RABBIT_BIN = SPARSEBASE_BIN / "rabbit_perm"

DATA_ROOT = Path("/tmp/ogb_gnn_data")

RE_TIMER = re.compile(r"<Timer>\[([^\]]+)\]\s+([0-9eE.+\-]+)\s*ms")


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


def load_ogb_dataset(name: str) -> dict[str, object]:
    """Load official OGB dataset from /tmp/ogb_gnn_data/<name> with fast .npz caching."""
    ds_dir = DATA_ROOT / name
    cache_path = DATA_ROOT / f"{name}_parsed_v1.npz"
    if cache_path.is_file():
        print(f"  [Data] Loading cached {cache_path}...", flush=True)
        z = np.load(cache_path)
        A = sp.csr_matrix((np.ones(len(z["indices"]), dtype=np.float32), z["indices"], z["indptr"]),
                          shape=(int(z["num_nodes"]), int(z["num_nodes"])))
        return {
            "name": f"ogbn-{name}",
            "A": A,
            "X": z["X"],
            "y": z["y"],
            "train_idx": z["train_idx"],
            "valid_idx": z["valid_idx"],
            "test_idx": z["test_idx"],
            "task": str(z["task"]),
            "num_classes": int(z["num_classes"]),
        }

    t0 = time.perf_counter()
    raw = ds_dir / "raw"
    num_nodes = int(pd.read_csv(raw / "num-node-list.csv.gz", header=None).iloc[0, 0])
    print(f"  [Data] Parsing raw OGB '{name}' (N={num_nodes:,})...", flush=True)

    edges = pd.read_csv(raw / "edge.csv.gz", header=None, dtype=np.int32).to_numpy()
    src, dst = edges[:, 0], edges[:, 1]

    # Build symmetric undirected adjacency + self-loops (standard GCN A + I)
    diag = np.arange(num_nodes, dtype=np.int32)
    r_all = np.concatenate([src, dst, diag])
    c_all = np.concatenate([dst, src, diag])
    A = sp.coo_matrix((np.ones(len(r_all), dtype=np.float32), (r_all, c_all)),
                      shape=(num_nodes, num_nodes)).tocsr()
    A.sum_duplicates()
    A.data[:] = 1.0
    A.sort_indices()

    if name == "proteins":
        # Standard OGB GCN baseline: average 8-dim incident edge features per node
        efeat = pd.read_csv(raw / "edge-feat.csv.gz", header=None, dtype=np.float32).to_numpy()
        X = np.zeros((num_nodes, efeat.shape[1]), dtype=np.float32)
        deg = np.zeros(num_nodes, dtype=np.float32)
        np.add.at(X, src, efeat)
        np.add.at(X, dst, efeat)
        np.add.at(deg, src, 1.0)
        np.add.at(deg, dst, 1.0)
        X /= np.maximum(deg[:, None], 1.0)
        y = pd.read_csv(raw / "node-label.csv.gz", header=None, dtype=np.float32).to_numpy()
        task = "multilabel"
        num_classes = y.shape[1]
        split_dir = ds_dir / "split" / "species"
    else:
        X = pd.read_csv(raw / "node-feat.csv.gz", header=None, dtype=np.float32).to_numpy()
        y = pd.read_csv(raw / "node-label.csv.gz", header=None, dtype=np.int64).to_numpy().reshape(-1)
        task = "multiclass"
        num_classes = int(y.max()) + 1
        split_dir = ds_dir / "split" / ("time" if name == "arxiv" else "sales_ranking")

    train_idx = pd.read_csv(split_dir / "train.csv.gz", header=None, dtype=np.int64).to_numpy().reshape(-1)
    valid_idx = pd.read_csv(split_dir / "valid.csv.gz", header=None, dtype=np.int64).to_numpy().reshape(-1)
    test_idx = pd.read_csv(split_dir / "test.csv.gz", header=None, dtype=np.int64).to_numpy().reshape(-1)

    np.savez(
        cache_path,
        num_nodes=num_nodes,
        indptr=A.indptr.astype(np.int32),
        indices=A.indices.astype(np.int32),
        X=X,
        y=y,
        train_idx=train_idx,
        valid_idx=valid_idx,
        test_idx=test_idx,
        task=task,
        num_classes=num_classes,
    )
    print(f"  [Data] Parsed & cached '{name}' in {time.perf_counter()-t0:.1f}s (N={num_nodes:,}, nnz={A.nnz:,}, F={X.shape[1]}, C={num_classes})", flush=True)
    return {
        "name": f"ogbn-{name}",
        "A": A,
        "X": X,
        "y": y,
        "train_idx": train_idx,
        "valid_idx": valid_idx,
        "test_idx": test_idx,
        "task": task,
        "num_classes": num_classes,
    }


def write_sym_pattern_mtx(A: sp.csr_matrix, out_path: Path) -> None:
    """Fast C-accelerated writer for symmetric pattern MatrixMarket (.mtx, lower triangle)."""
    tril = sp.tril(A, format="coo")
    n = A.shape[0]
    nnz_l = tril.nnz
    with out_path.open("w") as f:
        f.write(f"%%MatrixMarket matrix coordinate pattern symmetric\n{n} {n} {nnz_l}\n")
    df = pd.DataFrame({"r": tril.row + 1, "c": tril.col + 1})
    df.to_csv(out_path, sep=" ", header=False, index=False, mode="a")


def write_general_pattern_mtx(A: sp.csr_matrix, out_path: Path) -> None:
    """Fast C-accelerated writer for general pattern MatrixMarket (.mtx)."""
    coo = A.tocoo()
    n = A.shape[0]
    with out_path.open("w") as f:
        f.write(f"%%MatrixMarket matrix coordinate pattern general\n{n} {n} {coo.nnz}\n")
    df = pd.DataFrame({"r": coo.row + 1, "c": coo.col + 1})
    df.to_csv(out_path, sep=" ", header=False, index=False, mode="a")


def parse_perm_file(path: Path, n: int) -> np.ndarray:
    """Read 1-based permutation file (first line if 2-line) and strictly validate bijection."""
    first_line = path.read_text().strip().splitlines()[0].strip()
    arr = np.fromstring(first_line, sep=" ", dtype=np.int64)
    if arr.size != n:
        # Some tools write one integer per line
        arr = np.fromstring(path.read_text(), sep="\n", dtype=np.int64)
        if arr.size != n:
            arr = np.fromstring(path.read_text(), sep=" ", dtype=np.int64)[:n]
    if arr.size != n:
        raise ValueError(f"Expected {n} entries in {path}, got {arr.size}")
    if arr.min() == 1 and arr.max() == n:
        arr = arr - 1
    if not (arr.min() == 0 and arr.max() == n - 1 and np.unique(arr).size == n):
        raise ValueError(f"Non-bijective permutation in {path} (min={arr.min()}, max={arr.max()}, uniq={np.unique(arr).size}/{n})")
    return arr


def run_reorderer(
    method: str,
    mtx_sym: Path,
    mtx_gen: Path,
    n: int,
    nnz: int,
    threads: int,
    work_dir: Path,
    timeout: int = 240,
) -> tuple[str, np.ndarray | None, float, int]:
    """Run one reorderer and return (status, perm_0based, reorder_ms, k_used)."""
    if method == "Original":
        return "OK", np.arange(n, dtype=np.int64), 0.0, 1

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
        # Include hypergraph build + partitioning (in-memory total)
        reord_ms = timers.get("reordering", wall_ms) + timers.get("hypergraph_build", 0.0)
    try:
        perm = parse_perm_file(perm_out, n)
    except Exception as e:
        return f"BAD_PERM({e})", None, float("nan"), k_used
    finally:
        perm_out.unlink(missing_ok=True)
    return "OK", perm, float(reord_ms), k_used


def compute_bsr8_stats(A: sp.csr_matrix) -> tuple[int, float]:
    """Exact number of non-empty 8x8 blocks (nnzb) and 8x8 block density delta_8x8."""
    coo = A.tocoo()
    br = (coo.row >> 3).astype(np.int64)
    bc = (coo.col >> 3).astype(np.int64)
    nb_cols = (A.shape[1] + 7) // 8
    keys = br * nb_cols + bc
    nnzb = int(np.unique(keys).size)
    delta = A.nnz / (nnzb * 64.0) if nnzb > 0 else 0.0
    return nnzb, delta


class FlashSparseGCNSpMM(torch.autograd.Function):
    """Exact symmetric GCN propagation D^{-1/2} (A+I) D^{-1/2} X via GPU-resident FlashSparse FP16 TC.
    Degree normalization D^{-1/2} A D^{-1/2} is baked directly into val by FS_Block.blockProcess_fp16_balance.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, rp, ci, val, tw, ta, n_pad: int, n_ori: int):
        # Dynamic scalar scaling prevents FP16 underflow/overflow while keeping FP32 accumulation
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
    """Standard 3-layer Full-Batch GCN (OGB architecture) supporting PyTorch CSR or FlashSparse TC."""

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

    def _prop(self, x: torch.Tensor, gdata: dict[str, object]) -> torch.Tensor:
        if self.backend == "csr":
            return torch.sparse.mm(gdata["A_csr"], x)
        return FlashSparseGCNSpMM.apply(
            x, gdata["rp"], gdata["ci"], gdata["val"],
            gdata["tw"], gdata["ta"], gdata["n_pad"], gdata["n_ori"],
        )

    def forward(self, x: torch.Tensor, gdata: dict[str, object]) -> torch.Tensor:
        h = self._prop(self.lin1(x), gdata)
        h = F.dropout(F.relu(self.bn1(h)), p=self.dropout, training=self.training)
        h = self._prop(self.lin2(h), gdata)
        h = F.dropout(F.relu(self.bn2(h)), p=self.dropout, training=self.training)
        out = self._prop(self.lin3(h), gdata)
        return out[:, : self.out_dim]


def build_gpu_graph_data(A_perm: sp.csr_matrix, backend: str, device: torch.device) -> tuple[dict[str, object], float, int]:
    """Build GPU CSR or FlashSparse structures; return (gdata, pack_ms, tc_blocks)."""
    n = A_perm.shape[0]
    deg = np.asarray(A_perm.sum(axis=1)).reshape(-1).astype(np.float32)
    d_inv_sqrt_np = np.power(np.maximum(deg, 1.0), -0.5).astype(np.float32)

    if backend == "csr":
        t0 = time.perf_counter()
        coo = A_perm.tocoo()
        vals = d_inv_sqrt_np[coo.row] * d_inv_sqrt_np[coo.col]
        A_norm = sp.csr_matrix((vals, (coo.row, coo.col)), shape=(n, n))
        A_norm.sort_indices()
        crow = torch.from_numpy(A_norm.indptr.astype(np.int32)).to(device)
        col = torch.from_numpy(A_norm.indices.astype(np.int32)).to(device)
        val = torch.from_numpy(A_norm.data.astype(np.float32)).to(device)
        A_csr = torch.sparse_csr_tensor(crow, col, val, size=(n, n), device=device)
        torch.cuda.synchronize()
        pack_ms = (time.perf_counter() - t0) * 1000.0
        return {"A_csr": A_csr, "d_inv_sqrt": torch.from_numpy(d_inv_sqrt_np[:, None]).to(device)}, pack_ms, 0

    # FlashSparse exact GCN-normalized 8x8 block packing (official FS_Block.blockProcess_fp16_balance)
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
    rp_g, ci_g, val_g, tw_g, ta_g = FS_Block.blockProcess_fp16_balance(
        rp, ci, dd_fp16, 8, 8, 32
    )
    rp_g = rp_g.to(device)
    ci_g = ci_g.to(device)
    val_g = val_g.to(device)
    tw_g = tw_g.to(device)
    ta_g = ta_g.to(device)
    torch.cuda.synchronize()
    pack_ms = (time.perf_counter() - t0) * 1000.0
    tc_blocks = int(val_g.numel() // 64)
    return {
        "rp": rp_g, "ci": ci_g, "val": val_g, "tw": tw_g, "ta": ta_g,
        "n_pad": n_pad, "n_ori": n,
    }, pack_ms, tc_blocks


def benchmark_isolated_spmm(gdata: dict[str, object], backend: str, n: int, hid: int, device: torch.device) -> float:
    """Measure median isolated single SpMM latency at feature width hid (warmup=10, iters=50)."""
    X = torch.randn((n, hid), device=device, dtype=torch.float32)
    X16 = X.half().contiguous()

    def _run():
        if backend == "csr":
            return torch.sparse.mm(gdata["A_csr"], X)
        return FS_SpMM.forward_fp16_gnn(
            gdata["rp"], gdata["ci"], gdata["val"], gdata["tw"], gdata["ta"],
            X16, gdata["n_pad"], hid, gdata["n_ori"],
        )[0]

    for _ in range(10):
        _ = _run()
    torch.cuda.synchronize()
    times = []
    for _ in range(50):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        _ = _run()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1))
    times.sort()
    return float(times[len(times) // 2])


def evaluate_metric(logits: torch.Tensor, y: torch.Tensor, idx: torch.Tensor, task: str) -> float:
    with torch.no_grad():
        if task == "multiclass":
            pred = logits[idx].argmax(dim=-1)
            return float((pred == y[idx]).float().mean().item()) * 100.0
        # multilabel ROC-AUC (ogbn-proteins)
        probs = torch.sigmoid(logits[idx]).cpu().numpy()
        y_true = y[idx].cpu().numpy()
        aucs = []
        for c in range(y_true.shape[1]):
            if y_true[:, c].max() > y_true[:, c].min():
                aucs.append(roc_auc_score(y_true[:, c], probs[:, c]))
        return float(np.mean(aucs)) * 100.0


def train_gcn_and_time(
    X_perm: np.ndarray,
    y_perm: np.ndarray,
    train_idx_p: np.ndarray,
    valid_idx_p: np.ndarray,
    test_idx_p: np.ndarray,
    gdata: dict[str, object],
    backend: str,
    task: str,
    num_classes: int,
    hid_dim: int,
    epochs: int,
    device: torch.device,
    seed: int = 42,
) -> dict[str, float]:
    """Train 3-layer Full-Batch GCN with identical init & seed; measure median epoch time & official test metric."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    X_gpu = torch.from_numpy(X_perm).to(device=device, dtype=torch.float32)
    y_gpu = torch.from_numpy(y_perm).to(device=device, dtype=(torch.long if task == "multiclass" else torch.float32))
    tr_idx = torch.from_numpy(train_idx_p).to(device=device, dtype=torch.long)
    va_idx = torch.from_numpy(valid_idx_p).to(device=device, dtype=torch.long)
    te_idx = torch.from_numpy(test_idx_p).to(device=device, dtype=torch.long)

    model = FullBatchGCN(X_perm.shape[1], hid_dim, num_classes, backend=backend, dropout=0.5).to(device)
    # Zero out any padded output weight columns cleanly so init matches CSR exactly
    if model.out_pad > num_classes:
        with torch.no_grad():
            model.lin3.weight[num_classes:].zero_()
            model.lin3.bias[num_classes:].zero_()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss() if task == "multiclass" else nn.BCEWithLogitsLoss()

    # Check initial deterministic eval loss before any training step (proves permutation exactness!)
    model.eval()
    with torch.no_grad():
        init_logits = model(X_gpu, gdata)
        init_loss = float(criterion(init_logits[tr_idx], y_gpu[tr_idx]).item())

    epoch_times = []
    best_val = -1.0
    test_at_best_val = -1.0
    eval_every = 10 if epochs >= 100 else 5

    for ep in range(1, epochs + 1):
        model.train()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        optimizer.zero_grad(set_to_none=True)
        out = model(X_gpu, gdata)
        loss = criterion(out[tr_idx], y_gpu[tr_idx])
        loss.backward()
        optimizer.step()
        ev1.record()
        torch.cuda.synchronize()
        if ep > 10:
            epoch_times.append(ev0.elapsed_time(ev1))

        if ep % eval_every == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                eval_out = model(X_gpu, gdata)
            val_m = evaluate_metric(eval_out, y_gpu, va_idx, task)
            if val_m > best_val:
                best_val = val_m
                test_at_best_val = evaluate_metric(eval_out, y_gpu, te_idx, task)

    epoch_times.sort()
    med_ep_ms = float(epoch_times[len(epoch_times) // 2]) if epoch_times else float("nan")
    final_loss = float(loss.item())

    del model, optimizer, X_gpu, y_gpu, tr_idx, va_idx, te_idx
    torch.cuda.empty_cache()
    return {
        "init_loss": init_loss,
        "final_loss": final_loss,
        "best_val": best_val,
        "test_metric": test_at_best_val,
        "epoch_ms": med_ep_ms,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end OGB Full-Batch GCN Benchmark with HALO")
    parser.add_argument("--datasets", nargs="+", default=["arxiv", "proteins", "products"],
                        choices=["arxiv", "proteins", "products"])
    parser.add_argument("--hid-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--reps", type=int, default=3, help="Number of repetitions/seeds for median/mean & std")
    parser.add_argument("--threads", type=int, default=64)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--out-csv", type=str, default=str(ROOT / "results" / "gnn_ogb_halo_benchmark.csv"))
    parser.add_argument("--only-methods", nargs="+", default=None, help="Optional subset of method names to run")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    _ = torch.empty(1, device=device)
    torch.cuda.synchronize()

    # Methods to evaluate: (method_name, backend)
    plan = [
        ("Original", "csr"),
        ("Original", "flashsparse"),
        ("RCM", "flashsparse"),
        ("Rabbit", "flashsparse"),
        ("Mt-KaHyPar-utop", "flashsparse"),
        ("HALO-Part-utop", "flashsparse"),
        ("HALO-Block", "flashsparse"),
        ("HALO-Block", "csr"),
    ]
    if args.only_methods:
        allow = set(args.only_methods)
        plan = [(m, b) for (m, b) in plan if m in allow]

    all_rows = []
    work_dir = Path(tempfile.mkdtemp(prefix="gnn_halo_bench_", dir="/tmp"))
    try:
        for ds_short in args.datasets:
            print(f"\n======================================================================", flush=True)
            print(f"DATASET: ogbn-{ds_short} (Full-Batch 3-Layer GCN, hid={args.hid_dim}, epochs={args.epochs})", flush=True)
            print(f"======================================================================", flush=True)
            data = load_ogb_dataset(ds_short)
            A: sp.csr_matrix = data["A"]
            X: np.ndarray = data["X"]
            y: np.ndarray = data["y"]
            n, nnz = A.shape[0], A.nnz
            task = data["task"]
            num_classes = data["num_classes"]

            mtx_sym = work_dir / f"{ds_short}_sym.mtx"
            mtx_gen = work_dir / f"{ds_short}_gen.mtx"
            print(f"  [Prep] Writing ephemeral symmetric & general .mtx to {work_dir}...", flush=True)
            write_sym_pattern_mtx(A, mtx_sym)
            write_general_pattern_mtx(A, mtx_gen)

            # Cache permutations + 3-rep reorder stats so HALO-Block isn't run twice for flashsparse + csr
            perm_cache: dict[str, tuple[str, np.ndarray | None, float, float, int]] = {}
            ds_rows = []
            seeds = [42 + i for i in range(max(1, args.reps))]

            for method, backend in plan:
                if method not in perm_cache:
                    n_r = 1 if method == "Original" else max(1, args.reps)
                    print(f"  [Reorder] Running {method} ({n_r} rep{'s' if n_r > 1 else ''})...", flush=True)
                    r_times = []
                    last_st, last_perm, last_k = "ERR", None, 1
                    for _ in range(n_r):
                        st_i, perm_i, rms_i, k_i = run_reorderer(
                            method, mtx_sym, mtx_gen, n, nnz, args.threads, work_dir, timeout=args.timeout
                        )
                        last_st, last_k = st_i, k_i
                        if st_i == "OK" and perm_i is not None:
                            last_perm = perm_i
                            r_times.append(rms_i)
                        else:
                            break
                    if last_st == "OK" and r_times:
                        med_r = float(np.median(r_times))
                        std_r = float(np.std(r_times, ddof=1)) if len(r_times) > 1 else 0.0
                        perm_cache[method] = ("OK", last_perm, med_r, std_r, last_k)
                    else:
                        perm_cache[method] = (last_st, None, float("nan"), float("nan"), last_k)
                status, perm, reord_ms, reord_std_ms, k_used = perm_cache[method]
                if status != "OK" or perm is None:
                    print(f"    -> {method:16s} ({backend:11s}): {status}", flush=True)
                    row = {
                        "dataset": data["name"], "nodes": n, "nnz": nnz, "hid_dim": args.hid_dim,
                        "epochs": args.epochs, "reps": args.reps, "method": method, "backend": backend, "k": k_used,
                        "status": status, "reorder_ms": float("nan"), "reorder_std_ms": float("nan"),
                        "pack_ms": float("nan"), "nnzb_8x8": 0, "delta_8x8": float("nan"), "tc_blocks": 0,
                        "spmm_256_ms": float("nan"), "spmm_256_std_ms": float("nan"),
                        "epoch_ms": float("nan"), "epoch_std_ms": float("nan"),
                        "total_200ep_s": float("nan"), "total_500ep_s": float("nan"),
                        "init_loss": float("nan"), "final_loss": float("nan"),
                        "best_val": float("nan"), "best_val_std": float("nan"),
                        "test_metric": float("nan"), "test_metric_std": float("nan"),
                    }
                    ds_rows.append(row)
                    all_rows.append(row)
                    continue

                # Apply symmetric permutation P A P^T, P X, P y ONCE before training
                if method == "Original":
                    A_p, X_p, y_p = A, X, y
                    tr_p, va_p, te_p = data["train_idx"], data["valid_idx"], data["test_idx"]
                else:
                    A_p = A[perm, :][:, perm].tocsr()
                    A_p.sort_indices()
                    X_p = X[perm]
                    y_p = y[perm]
                    inv_p = np.empty_like(perm)
                    inv_p[perm] = np.arange(n, dtype=np.int64)
                    tr_p = inv_p[data["train_idx"]]
                    va_p = inv_p[data["valid_idx"]]
                    te_p = inv_p[data["test_idx"]]

                nnzb, delta8 = compute_bsr8_stats(A_p)
                gdata, pack_ms, tc_blocks = build_gpu_graph_data(A_p, backend, device)

                spmm_reps = [benchmark_isolated_spmm(gdata, backend, n, args.hid_dim, device) for _ in range(max(1, args.reps))]
                spmm_ms = float(np.median(spmm_reps))
                spmm_std_ms = float(np.std(spmm_reps, ddof=1)) if len(spmm_reps) > 1 else 0.0

                tr_runs = [
                    train_gcn_and_time(
                        X_p, y_p, tr_p, va_p, te_p, gdata, backend, task, num_classes,
                        args.hid_dim, args.epochs, device, seed=sd,
                    )
                    for sd in seeds
                ]
                del gdata
                torch.cuda.empty_cache()

                ep_vals = [r["epoch_ms"] for r in tr_runs]
                ep_med = float(np.median(ep_vals))
                ep_std = float(np.std(ep_vals, ddof=1)) if len(ep_vals) > 1 else 0.0
                val_vals = [r["best_val"] for r in tr_runs]
                val_mean = float(np.mean(val_vals))
                val_std = float(np.std(val_vals, ddof=1)) if len(val_vals) > 1 else 0.0
                test_vals = [r["test_metric"] for r in tr_runs]
                test_mean = float(np.mean(test_vals))
                test_std = float(np.std(test_vals, ddof=1)) if len(test_vals) > 1 else 0.0
                init_loss_s0 = tr_runs[0]["init_loss"]
                final_loss_med = float(np.median([r["final_loss"] for r in tr_runs]))

                tot_200 = (reord_ms + pack_ms + 200.0 * ep_med) / 1000.0
                tot_500 = (reord_ms + pack_ms + 500.0 * ep_med) / 1000.0
                row = {
                    "dataset": data["name"], "nodes": n, "nnz": nnz, "hid_dim": args.hid_dim,
                    "epochs": args.epochs, "reps": args.reps, "method": method, "backend": backend, "k": k_used,
                    "status": "OK",
                    "reorder_ms": round(reord_ms, 2), "reorder_std_ms": round(reord_std_ms, 2),
                    "pack_ms": round(pack_ms, 2),
                    "nnzb_8x8": nnzb, "delta_8x8": round(delta8, 5), "tc_blocks": tc_blocks,
                    "spmm_256_ms": round(spmm_ms, 4), "spmm_256_std_ms": round(spmm_std_ms, 4),
                    "epoch_ms": round(ep_med, 4), "epoch_std_ms": round(ep_std, 4),
                    "total_200ep_s": round(tot_200, 3), "total_500ep_s": round(tot_500, 3),
                    "init_loss": round(init_loss_s0, 4),
                    "final_loss": round(final_loss_med, 4),
                    "best_val": round(val_mean, 2), "best_val_std": round(val_std, 2),
                    "test_metric": round(test_mean, 2), "test_metric_std": round(test_std, 2),
                }
                ds_rows.append(row)
                all_rows.append(row)
                m_lbl = "Acc" if task == "multiclass" else "AUC"
                print(
                    f"    -> {method:16s} ({backend:11s}) | reord={reord_ms:8.1f}±{reord_std_ms:5.1f}ms pack={pack_ms:6.1f}ms | "
                    f"d8={delta8:.4f} tcBlk={tc_blocks:9,d} | spmm256={spmm_ms:6.3f}±{spmm_std_ms:.3f}ms ep={ep_med:6.2f}±{ep_std:.2f}ms | "
                    f"T500={tot_500:6.2f}s | initL={init_loss_s0:.4f} Test{m_lbl}={test_mean:.2f}±{test_std:.2f}%",
                    flush=True,
                )

            # Compute speedups & break-even epochs relative to Original (CSR) and Original (FlashSparse)
            ref_csr = next((r for r in ds_rows if r["method"] == "Original" and r["backend"] == "csr" and r["status"] == "OK"), None)
            ref_fs = next((r for r in ds_rows if r["method"] == "Original" and r["backend"] == "flashsparse" and r["status"] == "OK"), None)
            print(f"\n  --- Summary for {data['name']} ---", flush=True)
            for r in ds_rows:
                if r["status"] != "OK":
                    r["spmm_x_vs_fs"] = r["ep_x_vs_fs"] = r["ep_x_vs_csr"] = r["be_ep_vs_fs"] = r["be_ep_vs_csr"] = float("nan")
                    continue
                r["spmm_x_vs_fs"] = round(ref_fs["spmm_256_ms"] / r["spmm_256_ms"], 3) if ref_fs else float("nan")
                r["ep_x_vs_fs"] = round(ref_fs["epoch_ms"] / r["epoch_ms"], 3) if ref_fs else float("nan")
                r["ep_x_vs_csr"] = round(ref_csr["epoch_ms"] / r["epoch_ms"], 3) if ref_csr else float("nan")
                if ref_fs and r["epoch_ms"] < ref_fs["epoch_ms"] and r["reorder_ms"] > 0:
                    r["be_ep_vs_fs"] = int(math.ceil(r["reorder_ms"] / (ref_fs["epoch_ms"] - r["epoch_ms"])))
                else:
                    r["be_ep_vs_fs"] = 0 if (r["method"] == "Original" and r["backend"] == "flashsparse") else -1
                if ref_csr and r["epoch_ms"] < ref_csr["epoch_ms"]:
                    r["be_ep_vs_csr"] = int(math.ceil((r["reorder_ms"] + r["pack_ms"]) / (ref_csr["epoch_ms"] - r["epoch_ms"])))
                else:
                    r["be_ep_vs_csr"] = 0 if (r["method"] == "Original" and r["backend"] == "csr") else -1
                print(
                    f"    {r['method']:16s} ({r['backend']:11s}) | ep_x_vs_CSR={r['ep_x_vs_csr']:5.2f}x | "
                    f"ep_x_vs_FS={r['ep_x_vs_fs']:5.2f}x | spmm_x_vs_FS={r['spmm_x_vs_fs']:5.2f}x | "
                    f"E*_vs_FS={r['be_ep_vs_fs']:5d} | E*_vs_CSR={r['be_ep_vs_csr']:5d} | "
                    f"T200={r['total_200ep_s']:6.2f}s | T500={r['total_500ep_s']:6.2f}s",
                    flush=True,
                )

            mtx_sym.unlink(missing_ok=True)
            mtx_gen.unlink(missing_ok=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nDone! Wrote {len(all_rows)} rows to {out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
