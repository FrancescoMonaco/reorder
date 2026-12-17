#!/usr/bin/env python3
"""
Falsification / Prototype Experiment:
Permute-then-Block-Prune (HALO-Block P W Q^T -> b x b Block Pruning) on Gemma-2-9B-IT
=====================================================================================
Tests whether 2D HALO-Block co-reordering of a high-saliency Wanda backbone meaningfully
improves b x b block-sparse pruning accuracy over BOTH:
  - Naive b x b block pruning (original neuron/channel order)
  - Random-order b x b block pruning (checks native architectural block locality)
  - 1D Saliency-Sort + b x b block pruning (strong trivial baseline: sort rows & cols by
    row/col sum of S^2 descending, capturing rank-1 channel/neuron outlier structure)
and benchmarks against:
  - Unstructured Wanda (per-row and global, accuracy ceiling)
  - 2:4 Semi-Structured Wanda (at s=0.50, NVIDIA hardware semi-structured baseline)

Evaluates on held-out disjoint C4 validation activations X_val:
  - Exact relative layer-output reconstruction error: ||W X_val - W_hat X_val||_F / ||W X_val||_F
  - Retained Wanda squared saliency: sum_{(i,j) in kept} S_ij^2 / sum S_ij^2
  - Retained Wanda L1 saliency: sum_{(i,j) in kept} S_ij / sum S_ij
"""

from __future__ import annotations

import csv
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
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
HALO_BENCH = ROOT / "build" / "halo_bench"
C4_DIR = Path("/home/francescopio.monaco/prun/prun/datasets/c4")
C4_TRAIN = C4_DIR / "c4_train_subset.parquet"
C4_VAL = C4_DIR / "c4_validation_subset.parquet"

TARGET_LAYERS = [
    "model.layers.0.mlp.up_proj",
    "model.layers.20.mlp.up_proj",
    "model.layers.20.mlp.down_proj",
    "model.layers.20.self_attn.q_proj",
    "model.layers.41.mlp.up_proj",
]

BLOCK_SIZES = [8, 16]
SPARSITIES = [0.50, 0.70, 0.80]
HALO_ALPHAS = [0.02, 0.05, 0.10]

RE_TIMER = re.compile(r"<Timer>\[([^\]]+)\]\s+([0-9eE.+\-]+)\s*ms")


def write_mask_mtx(mask_bool: np.ndarray, out_path: Path) -> int:
    rows, cols = np.nonzero(mask_bool)
    nnz = len(rows)
    m, n = mask_bool.shape
    with out_path.open("wb") as f:
        f.write(f"%%MatrixMarket matrix coordinate pattern general\n{m} {n} {nnz}\n".encode())
        chunk = 500_000
        for s in range(0, nnz, chunk):
            e = min(nnz, s + chunk)
            lines = [f"{r+1} {c+1}\n" for r, c in zip(rows[s:e].tolist(), cols[s:e].tolist())]
            f.write("".join(lines).encode())
    return nnz


def run_halo_block(mtx_path: Path, work_dir: Path, b: int, threads: int = 64) -> tuple[np.ndarray, np.ndarray, float]:
    rperm_p = work_dir / f"halo_b{b}.rperm"
    cperm_p = work_dir / f"halo_b{b}.cperm"
    cmd = [
        str(HALO_BENCH), str(mtx_path),
        "--mode", "block",
        "--b", str(b), "--K", "8",
        "--threads", str(threads),
        "--reps", "1",
        "--output-perm", str(rperm_p),
        "--output-col-perm", str(cperm_p),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    text = res.stdout + "\n" + res.stderr
    timers = {k: float(v) for k, v in RE_TIMER.findall(text)}
    rperm = np.fromstring(rperm_p.read_text().strip(), sep=" ", dtype=np.int64) - 1
    cperm = np.fromstring(cperm_p.read_text().strip(), sep=" ", dtype=np.int64) - 1
    rperm_p.unlink(missing_ok=True)
    cperm_p.unlink(missing_ok=True)
    return rperm, cperm, timers.get("reordering", float("nan"))


def eval_mask(
    W: torch.Tensor,
    S: torch.Tensor,
    S2: torch.Tensor,
    mask: torch.Tensor,
    X_val: torch.Tensor,
    Y_ref: torch.Tensor,
    Y_ref_norm: float,
    total_S: float,
    total_S2: float,
) -> dict[str, float]:
    W_hat = W * mask
    Y_hat = W_hat @ X_val
    rel_err = float(torch.linalg.norm(Y_ref - Y_hat).item() / max(Y_ref_norm, 1e-12))
    ret_s1 = float((S * mask).sum().item() / max(total_S, 1e-12))
    ret_s2 = float((S2 * mask).sum().item() / max(total_S2, 1e-12))
    true_sp = 1.0 - float(mask.float().mean().item())
    return {
        "true_sparsity": true_sp,
        "rel_out_err": rel_err,
        "ret_s1_pct": 100.0 * ret_s1,
        "ret_s2_pct": 100.0 * ret_s2,
    }


def block_prune_mask_from_perm(
    S2: torch.Tensor,
    rperm: torch.Tensor,
    cperm: torch.Tensor,
    b: int,
    sparsity: float,
) -> torch.Tensor:
    """Permute S2 by (rperm, cperm), keep top (1-sparsity) bxb tiles by sum(S2), and map mask back to original order."""
    m, k = S2.shape
    assert m % b == 0 and k % b == 0, f"Shape ({m},{k}) not divisible by b={b}"
    mb, kb = m // b, k // b
    S2_p = S2[rperm][:, cperm]
    tile_scores = S2_p.view(mb, b, kb, b).sum(dim=(1, 3)).reshape(-1)
    n_tiles = tile_scores.numel()
    n_keep = int(round((1.0 - sparsity) * n_tiles))
    n_keep = max(1, min(n_tiles, n_keep))
    topk_idx = torch.topk(tile_scores, k=n_keep, largest=True, sorted=False).indices
    tile_mask = torch.zeros(n_tiles, dtype=torch.bool, device=S2.device)
    tile_mask[topk_idx] = True
    mask_p = tile_mask.view(mb, 1, kb, 1).expand(mb, b, kb, b).reshape(m, k)

    # Invert permutation back to original matrix coordinates for apples-to-apples W_hat @ X_val evaluation
    inv_r = torch.empty_like(rperm)
    inv_r[rperm] = torch.arange(m, device=rperm.device)
    inv_c = torch.empty_like(cperm)
    inv_c[cperm] = torch.arange(k, device=cperm.device)
    return mask_p[inv_r][:, inv_c]


def main() -> int:
    t0 = time.time()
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

    print("[2/4] Collecting Wanda calibration norms (32 train seqs) & disjoint held-out X_val (1024 val tokens)...", flush=True)
    ds_train = load_dataset("parquet", data_files=str(C4_TRAIN), split="train")
    calib_inputs = []
    for item in ds_train:
        txt = item.get("text", "")
        if len(txt) < 400:
            continue
        enc = tokenizer(txt, truncation=True, max_length=512, return_tensors="pt")
        if enc["input_ids"].shape[1] >= 256:
            calib_inputs.append(enc["input_ids"])
        if len(calib_inputs) >= 32:
            break

    val_inputs = []
    val_tokens = 0
    if C4_VAL.is_file():
        ds_val = load_dataset("parquet", data_files=str(C4_VAL), split="train")
        val_iter = ds_val
        val_src = str(C4_VAL.name)
    else:
        # Disjoint slice of train parquet after the first 200 items
        val_iter = ds_train.select(range(200, min(len(ds_train), 400)))
        val_src = "c4_train_disjoint_slice"
    for item in val_iter:
        txt = item.get("text", "")
        if len(txt) < 400:
            continue
        enc = tokenizer(txt, truncation=True, max_length=512, return_tensors="pt")
        if enc["input_ids"].shape[1] >= 256:
            val_inputs.append(enc["input_ids"])
            val_tokens += int(enc["input_ids"].shape[1])
        if val_tokens >= 1024:
            break
    print(f"      Calib: {len(calib_inputs)} seqs | Val ({val_src}): {len(val_inputs)} seqs ({val_tokens} tokens).", flush=True)

    named_mods = dict(model.named_modules())
    act_sq_sum: dict[str, torch.Tensor] = {}
    val_acts: dict[str, list[torch.Tensor]] = {lname: [] for lname in TARGET_LAYERS}
    mode_flag = {"phase": "calib"}
    hooks = []

    def make_hook(lname: str):
        def _hook(_mod, inp):
            x = inp[0].detach().float()
            x2d = x.reshape(-1, x.shape[-1])
            if mode_flag["phase"] == "calib":
                sq = (x2d * x2d).sum(dim=0)
                if lname not in act_sq_sum:
                    act_sq_sum[lname] = sq
                else:
                    act_sq_sum[lname] += sq
            else:
                val_acts[lname].append(x2d.cpu())
        return _hook

    for lname in TARGET_LAYERS:
        hooks.append(named_mods[lname].register_forward_pre_hook(make_hook(lname)))

    with torch.no_grad():
        mode_flag["phase"] = "calib"
        for ids in calib_inputs:
            model(ids.to(device))
        mode_flag["phase"] = "val"
        for ids in val_inputs:
            model(ids.to(device))

    for h in hooks:
        h.remove()

    layer_data = {}
    for lname in TARGET_LAYERS:
        W = named_mods[lname].weight.detach().float().cpu()
        s_col = torch.sqrt(act_sq_sum[lname].cpu().clamp_min(1e-12))
        X_val = torch.cat(val_acts[lname], dim=0)[:1024, :].T.contiguous()  # [k, 1024]
        layer_data[lname] = (W, s_col, X_val)
    del model
    torch.cuda.empty_cache()
    print(f"[3/4] Freed model from GPU ({time.time() - t0:.1f}s elapsed). Running permute-then-block-prune comparison...", flush=True)

    rows = []
    work_dir = Path(tempfile.mkdtemp(prefix="gemma_blkprune_", dir="/tmp"))
    try:
        rng = np.random.default_rng(42)
        for lname in TARGET_LAYERS:
            W_cpu, s_col_cpu, X_val_cpu = layer_data[lname]
            m, k = W_cpu.shape
            W = W_cpu.to(device)
            s_col = s_col_cpu.to(device)
            X_val = X_val_cpu.to(device)
            S = W.abs() * s_col.unsqueeze(0)
            S2 = S * S
            Y_ref = W @ X_val
            Y_ref_norm = float(torch.linalg.norm(Y_ref).item())
            total_S = float(S.sum().item())
            total_S2 = float(S2.sum().item())

            # Common permutations that don't depend on b or alpha:
            id_r = torch.arange(m, device=device)
            id_c = torch.arange(k, device=device)
            rand_r = torch.tensor(rng.permutation(m), device=device, dtype=torch.long)
            rand_c = torch.tensor(rng.permutation(k), device=device, dtype=torch.long)
            sort1d_r = torch.argsort(S2.sum(dim=1), descending=True)
            sort1d_c = torch.argsort(S2.sum(dim=0), descending=True)
            # Also 1D sort by L1 saliency sum (check if similar)
            sort1d_l1_r = torch.argsort(S.sum(dim=1), descending=True)
            sort1d_l1_c = torch.argsort(S.sum(dim=0), descending=True)

            # Precompute HALO-Block permutations per (alpha, b)
            halo_perms: dict[tuple[float, int], tuple[torch.Tensor, torch.Tensor, float]] = {}
            for alpha in HALO_ALPHAS:
                flat = S.view(-1)
                k_thresh = int(round((1.0 - alpha) * flat.numel()))
                thresh = torch.kthvalue(flat, k_thresh).values
                backbone = (S > thresh).cpu().numpy()
                mtx_p = work_dir / "backbone.mtx"
                write_mask_mtx(backbone, mtx_p)
                for b in BLOCK_SIZES:
                    rp_np, cp_np, h_ms = run_halo_block(mtx_p, work_dir, b=b, threads=64)
                    # Verify bijection
                    assert len(rp_np) == m and len(cp_np) == k
                    assert np.all(np.sort(rp_np) == np.arange(m))
                    assert np.all(np.sort(cp_np) == np.arange(k))
                    halo_perms[(alpha, b)] = (
                        torch.tensor(rp_np, device=device, dtype=torch.long),
                        torch.tensor(cp_np, device=device, dtype=torch.long),
                        h_ms,
                    )
                mtx_p.unlink(missing_ok=True)

            # Quick numerical equivalence check on first HALO perm: || (P W_hat' Q) X - P^T (W_hat' (Q X)) || == 0
            rp0, cp0, _ = halo_perms[(HALO_ALPHAS[1], BLOCK_SIZES[0])]
            m_test = block_prune_mask_from_perm(S2, rp0, cp0, b=8, sparsity=0.50)
            y_orig_space = (W * m_test) @ X_val
            W_p = (W * m_test)[rp0][:, cp0]
            y_perm_space = W_p @ X_val[cp0, :]
            equiv_err = float(torch.max(torch.abs(y_orig_space[rp0, :] - y_perm_space)).item())
            assert equiv_err < 1e-2, f"Permutation equivalence mismatch: {equiv_err}"

            short_layer = lname.split("layers.")[1]
            print(f"\n=== Layer {short_layer} ({m}x{k}) [perm_equiv_err={equiv_err:.2e}] ===", flush=True)

            for sp in SPARSITIES:
                # 1. Unstructured Wanda (Global)
                flat = S.view(-1)
                k_prune = int(round(sp * flat.numel()))
                thresh_g = torch.kthvalue(flat, k_prune).values
                mask_ug = S > thresh_g
                res_ug = eval_mask(W, S, S2, mask_ug, X_val, Y_ref, Y_ref_norm, total_S, total_S2)
                rows.append({"layer": short_layer, "shape": f"{m}x{k}", "b": 1, "sparsity": f"{sp:.2f}", "method": "Unstruct_Wanda_Global", "halo_ms": 0.0, **res_ug})

                # 2. Unstructured Wanda (Per-Row)
                k_pr_row = int(round(sp * k))
                thresh_r = torch.kthvalue(S, k_pr_row, dim=1, keepdim=True).values
                mask_ur = S > thresh_r
                res_ur = eval_mask(W, S, S2, mask_ur, X_val, Y_ref, Y_ref_norm, total_S, total_S2)
                rows.append({"layer": short_layer, "shape": f"{m}x{k}", "b": 1, "sparsity": f"{sp:.2f}", "method": "Unstruct_Wanda_Row", "halo_ms": 0.0, **res_ur})

                # 3. 2:4 Semi-Structured Wanda (at s=0.50 only)
                res_24 = None
                if abs(sp - 0.50) < 1e-6:
                    S_grp = S.view(m, k // 4, 4)
                    _, top2 = torch.topk(S_grp, k=2, dim=-1)
                    mask_24 = torch.zeros_like(S_grp, dtype=torch.bool)
                    mask_24.scatter_(-1, top2, True)
                    mask_24 = mask_24.view(m, k)
                    res_24 = eval_mask(W, S, S2, mask_24, X_val, Y_ref, Y_ref_norm, total_S, total_S2)
                    rows.append({"layer": short_layer, "shape": f"{m}x{k}", "b": 4, "sparsity": f"{sp:.2f}", "method": "SemiStruct_2to4_Wanda", "halo_ms": 0.0, **res_24})

                for b in BLOCK_SIZES:
                    methods = [
                        ("Block_Naive_Orig", id_r, id_c, 0.0),
                        ("Block_Random_Order", rand_r, rand_c, 0.0),
                        ("Block_1D_Sort_S2", sort1d_r, sort1d_c, 0.0),
                        ("Block_1D_Sort_S1", sort1d_l1_r, sort1d_l1_c, 0.0),
                    ]
                    for alpha in HALO_ALPHAS:
                        rp, cp, h_ms = halo_perms[(alpha, b)]
                        methods.append((f"Block_HALO_a{int(alpha*100):02d}", rp, cp, h_ms))

                    summary_parts = []
                    for mname, rp, cp, h_ms in methods:
                        mask_b = block_prune_mask_from_perm(S2, rp, cp, b=b, sparsity=sp)
                        res = eval_mask(W, S, S2, mask_b, X_val, Y_ref, Y_ref_norm, total_S, total_S2)
                        rows.append({
                            "layer": short_layer, "shape": f"{m}x{k}", "b": b,
                            "sparsity": f"{sp:.2f}", "method": mname, "halo_ms": round(h_ms, 1),
                            **res,
                        })
                        if mname in ("Block_Naive_Orig", "Block_1D_Sort_S2", "Block_HALO_a02", "Block_HALO_a05", "Block_HALO_a10"):
                            short_m = mname.replace("Block_", "")
                            summary_parts.append(f"{short_m}={res['rel_out_err']:.4f}")
                    extra = f" | 2:4={res_24['rel_out_err']:.4f}" if res_24 else ""
                    print(
                        f"  s={sp:.2f} b={b:2d} | UnstrG={res_ug['rel_out_err']:.4f} UnstrR={res_ur['rel_out_err']:.4f}{extra} | "
                        + " ".join(summary_parts),
                        flush=True,
                    )

            del W, s_col, X_val, S, S2, Y_ref
            torch.cuda.empty_cache()
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    out_csv = ROOT / "results" / "gemma_block_prune_halo.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n[4/4] Done in {time.time() - t0:.1f}s! Wrote {len(rows)} rows to {out_csv}", flush=True)

    # Print clean aggregate summary table averaged across all 5 layers
    print("\n=== AGGREGATE MEAN ACROSS 5 GEMMA-2-9B-IT LAYERS (Held-out C4 Rel Output Error & Retained S^2 %) ===")
    for sp in SPARSITIES:
        sp_s = f"{sp:.2f}"
        print(f"\n--- Sparsity s = {sp_s} ---")
        for b in [1, 4, 8, 16]:
            sub = [r for r in rows if r["sparsity"] == sp_s and r["b"] == b]
            if not sub:
                continue
            by_m: dict[str, list[dict]] = {}
            for r in sub:
                by_m.setdefault(r["method"], []).append(r)
            for mname, grp in by_m.items():
                mean_err = sum(r["rel_out_err"] for r in grp) / len(grp)
                mean_s2 = sum(r["ret_s2_pct"] for r in grp) / len(grp)
                mean_s1 = sum(r["ret_s1_pct"] for r in grp) / len(grp)
                mean_ms = sum(r["halo_ms"] for r in grp) / len(grp)
                print(
                    f"  b={b:2d} {mname:24s} | rel_out_err = {mean_err:.4f} | ret_S2 = {mean_s2:6.2f}% | ret_S1 = {mean_s1:6.2f}% | halo_ms = {mean_ms:6.1f}",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
