#!/usr/bin/env python3
"""
Tufte-Style Plots & LaTeX Booktabs Tables for GPU SpMM / BSR Amortization
=========================================================================
Reads per-matrix CSVs from scripts/run_spmm_amortization.py (either the
7-matrix deep-dive suite OR the 137-matrix extended nnz>=1M corpus) and
generates publication-ready figures + drop-in LaTeX tables:

  1. Per-matrix dot/lollipop figures (when <= 15 matrices):
       spmm_speedup_amortization_<kernel>.{pdf,png}
  2. Corpus-scale Tufte Performance Profile & Amortization CDF (always):
       corpus_profile_amortization_<kernel>.{pdf,png}
         - Panel A: Survival curve (% of matrices achieving >= tau speedup
                    vs. unreordered cuSPARSE-CSR FP32)
         - Panel B: Amortization CDF (% of matrices breaking even within
                    <= I iterations, charging reorder_ms + convert_ms)
  3. Multi-kernel Geometric-Mean Summary (Cleveland dot plot):
       corpus_geomean_summary.{pdf,png}
  4. BSR-8 Block Density & Memory Footprint Pareto:
       bsr_density_memory_pareto.{pdf,png}
  5. Drop-in LaTeX booktabs tables:
       spmm_amortization_summary.tex  (main paper: geomean, median I*, win %)
       spmm_amortization_tables.tex   (per-matrix table / appendix)

Usage:
  # 7-matrix deep dive (excluding 75%-dense Wanda matrices):
  python3 scripts/plot_spmm_amortization.py \\
      --csv-dir results/spmm_amortization \\
      --exclude-dense \\
      --out-dir plots/spmm_amortization

  # 137-matrix extended (nnz >= 1M) corpus:
  python3 scripts/plot_spmm_amortization.py \\
      --csv-dir results/spmm_amortization_extended_1m \\
      --out-dir plots/spmm_amortization_extended_1m
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Muted Tufte palette consistent with plot_gnn_ogb.py & plot_extreme_k.py
METHOD_STYLE = {
    "HALO-Block":         {"color": "#1b4965", "marker": "o", "ls": "-",  "lw": 2.4, "label": "HALO-Block"},
    "HALO-Part-utop":     {"color": "#2c6e91", "marker": "s", "ls": "-",  "lw": 2.1, "label": "HALO-Part ($k^\\star$)"},
    "HALO-Part-k64":      {"color": "#5fa8d3", "marker": "s", "ls": "--", "lw": 1.6, "label": "HALO-Part (k=64)"},
    "RCM":                {"color": "#6b8e23", "marker": "D", "ls": "--", "lw": 1.8, "label": "RCM"},
    "Rabbit":             {"color": "#0f766e", "marker": "P", "ls": "-.", "lw": 1.8, "label": "Rabbit"},
    "METIS-k64":          {"color": "#8c564b", "marker": "v", "ls": ":",  "lw": 1.6, "label": "METIS (k=64)"},
    "METIS-utop":         {"color": "#6f3f35", "marker": "v", "ls": "-.", "lw": 1.6, "label": "METIS ($k^\\star$)"},
    "Mt-KaHyPar-HG-k64":  {"color": "#c85a32", "marker": "^", "ls": "--", "lw": 1.8, "label": "Mt-KaHyPar (k=64)"},
    "Mt-KaHyPar-HG-utop": {"color": "#b03a2e", "marker": "^", "ls": "-.", "lw": 2.0, "label": "Mt-KaHyPar ($k^\\star$)"},
    "Mt-KaHyPar-HG-ext":  {"color": "#9b2226", "marker": "<", "ls": "-",  "lw": 1.9, "label": "Mt-KaHyPar (N/8)"},
    "PaToH-Speed-k64":    {"color": "#7b6d8d", "marker": ">", "ls": ":",  "lw": 1.6, "label": "PaToH (k=64)"},
    "PaToH-Speed-ext":    {"color": "#524175", "marker": "X", "ls": "-.", "lw": 1.6, "label": "PaToH (N/8)"},
    "Original":           {"color": "#64748b", "marker": "x", "ls": ":",  "lw": 1.5, "label": "Original (Scrambled)"},
}

METHOD_ORDER = [
    "HALO-Block",
    "HALO-Part-utop",
    "HALO-Part-k64",
    "RCM",
    "Rabbit",
    "METIS-k64",
    "METIS-utop",
    "Mt-KaHyPar-HG-k64",
    "Mt-KaHyPar-HG-utop",
    "Mt-KaHyPar-HG-ext",
    "PaToH-Speed-k64",
    "PaToH-Speed-ext",
]

KERNEL_PRETTY = {
    "cusparse_csr_fp32": "cuSPARSE CSR (FP32)",
    "cusparse_csr_fp16": "cuSPARSE CSR (FP16)",
    "cusparse_bsr8_fp32": "cuSPARSE BSR 8×8 (FP32)",
    "cusparse_bsr8_fp16": "cuSPARSE BSR 8×8 (FP16)",
    "cusparse_bsr16_fp32": "cuSPARSE BSR 16×16 (FP32)",
    "cusparse_bsr16_fp16": "cuSPARSE BSR 16×16 (FP16)",
    "flashsparse_8x8": "FlashSparse 8×8 (FP16 TC)",
    "flashsparse_16x8": "FlashSparse 16×8 (FP16 TC)",
    "dtc_spmm": "DTC-SpMM (TF32 TC)",
    "accspmm": "AccSpMM (TF32 TC)",
    "aspt": "ASpT (FP32)",
}

SHORT_MAT_NAMES = {
    "nd12k": "nd12k",
    "coPapersCiteseer": "coPapers",
    "Long_Coup_dt0": "LongCoup",
    "nlpkkt120": "nlpkkt120",
    "ljournal-2008": "ljournal",
    "wb-edu": "wb-edu",
    "kron_g500-logn20": "kron-20",
    "SPRINkLE__meta-llama-Llama-3.1-8B-Instruct_matrices__matrices__wanda__model_layers_0_mlp_up_proj": "Llama-up",
    "SPRINkLE__meta-llama-Llama-3.1-8B-Instruct_matrices__matrices__wanda__model_layers_0_mlp_down_proj": "Llama-down",
}


def setup_tufte_rc() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
        "font.size": 11.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.titlepad": 10.0,
        "axes.labelsize": 11.5,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 4.2,
        "ytick.major.size": 4.2,
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "axes.grid": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
    })


def pfloat(s: str | None) -> float:
    if s is None or s == "":
        return float("nan")
    if s == "inf":
        return float("inf")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def geomean(vals: list[float]) -> float:
    pos = [v for v in vals if not math.isnan(v) and math.isfinite(v) and v > 0.0]
    if not pos:
        return float("nan")
    return float(math.exp(sum(math.log(v) for v in pos) / len(pos)))


def load_rows(csv_paths: list[Path], n_cols: int, exclude_dense: bool) -> list[dict[str, str]]:
    all_rows: list[dict[str, str]] = []
    seen = set()
    for p in csv_paths:
        if not p.is_file():
            continue
        with p.open("r", newline="") as f:
            for r in csv.DictReader(f):
                if str(r.get("n_cols")) != str(n_cols):
                    continue
                if exclude_dense:
                    nr = pfloat(r.get("rows"))
                    nc = pfloat(r.get("cols"))
                    nnz = pfloat(r.get("nnz"))
                    if nr > 0 and nc > 0 and (nnz / (nr * nc)) >= 0.50:
                        continue
                key = (r.get("matrix"), r.get("method"), r.get("kernel"), r.get("n_cols"))
                if key in seen:
                    continue
                seen.add(key)
                all_rows.append(r)
    return all_rows


def scatter_styled(ax, xs, ys, st, size=42, label=None, zorder=3) -> None:
    kwargs = {"color": st["color"], "marker": st["marker"], "s": size, "zorder": zorder}
    if label is not None:
        kwargs["label"] = label
    if st["marker"] in ("x", "+"):
        kwargs["linewidths"] = 1.2
    else:
        kwargs["edgecolors"] = "white"
        kwargs["linewidths"] = 0.4
    ax.scatter(xs, ys, **kwargs)


def plot_per_matrix_speedup_amortization(
    rows: list[dict[str, str]],
    target_kernel: str,
    out_dir: Path,
) -> None:
    """Two-panel Tufte per-matrix figure (best for <= 15 matrices)."""
    by_mat_method: dict[tuple[str, str], dict[str, str]] = {}
    matrices: list[str] = []
    for r in rows:
        if r.get("kernel") != target_kernel:
            continue
        m = r["matrix"]
        if m not in matrices:
            matrices.append(m)
        by_mat_method[(m, r["method"])] = r

    if not matrices or len(matrices) > 15:
        return

    present_methods = [
        meth for meth in METHOD_ORDER
        if any((m, meth) in by_mat_method for m in matrices)
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), gridspec_kw={"wspace": 0.28})
    x = np.arange(len(matrices))
    n_m = max(1, len(present_methods))
    offsets = np.linspace(-0.28, 0.28, n_m) if n_m > 1 else np.array([0.0])

    ax1.axhline(1.0, color="#888888", linestyle="--", linewidth=0.8, zorder=1)
    for idx, meth in enumerate(present_methods):
        st = METHOD_STYLE[meth]
        xs, ys = [], []
        for mi, mat in enumerate(matrices):
            r = by_mat_method.get((mat, meth))
            if not r or r.get("kernel_status") != "OK":
                continue
            sp = pfloat(r.get("speedup_vs_orig_csr32"))
            if not math.isnan(sp) and math.isfinite(sp):
                xs.append(mi + offsets[idx])
                ys.append(sp)
        if xs:
            scatter_styled(ax1, xs, ys, st, size=42, label=st["label"])
            for xi, yi in zip(xs, ys):
                ax1.plot([xi, xi], [1.0, yi], color=st["color"], alpha=0.30, linewidth=1.1, zorder=2)

    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT_MAT_NAMES.get(m, m) for m in matrices], rotation=22, ha="right")
    ax1.set_ylabel("Speedup vs. Unreordered cuSPARSE-CSR (×)")
    ax1.set_title(f"(a) {KERNEL_PRETTY.get(target_kernel, target_kernel)} Speedup", loc="left", fontweight="bold")
    ax1.yaxis.grid(True, linestyle=":", color="#e2e8f0", linewidth=0.7)
    ax1.set_axisbelow(True)

    ax2.axhline(100, color="#94a3b8", linestyle=":", linewidth=1.0, zorder=1)
    ax2.axhline(1000, color="#64748b", linestyle="--", linewidth=1.0, zorder=1)
    ax2.text(0.99, 118, "100 iters", fontsize=9.5, color="#475569", ha="right",
             transform=ax2.get_yaxis_transform())
    ax2.text(0.99, 1200, "1,000 iters", fontsize=9.5, color="#475569", ha="right",
             transform=ax2.get_yaxis_transform())

    any_be = False
    for idx, meth in enumerate(present_methods):
        st = METHOD_STYLE[meth]
        xs, ys = [], []
        for mi, mat in enumerate(matrices):
            r = by_mat_method.get((mat, meth))
            if not r or r.get("kernel_status") != "OK":
                continue
            be = pfloat(r.get("breakeven_iters_vs_csr32"))
            if not math.isnan(be) and math.isfinite(be) and be > 0:
                xs.append(mi + offsets[idx])
                ys.append(be)
                any_be = True
        if xs:
            scatter_styled(ax2, xs, ys, st, size=42)

    ax2.set_xticks(x)
    ax2.set_xticklabels([SHORT_MAT_NAMES.get(m, m) for m in matrices], rotation=22, ha="right")
    if any_be:
        ax2.set_yscale("log")
    ax2.set_ylabel("Break-Even Iterations $I^\\star$ (log, lower is better)")
    ax2.set_title("(b) End-to-End Amortization (Reorder + Convert)", loc="left", fontweight="bold")
    ax2.yaxis.grid(True, linestyle=":", color="#e2e8f0", linewidth=0.7)
    ax2.set_axisbelow(True)

    handles, labels = ax1.get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels,
            loc="upper center", bbox_to_anchor=(0.5, 1.07),
            ncol=min(5, len(handles)), frameon=False, handletextpad=0.35, columnspacing=1.0,
        )

    out_base = out_dir / f"spmm_speedup_amortization_{target_kernel}"
    fig.savefig(out_base.with_suffix(".pdf"))
    fig.savefig(out_base.with_suffix(".png"))
    plt.close(fig)
    print(f"[plot] Saved {out_base.with_suffix('.pdf')} and .png")


def plot_corpus_profile_and_amortization_cdf(
    rows: list[dict[str, str]],
    target_kernel: str,
    out_dir: Path,
) -> None:
    """Two-panel Tufte corpus figure: Speedup Survival Profile + Amortization Break-Even CDF."""
    sub = [r for r in rows if r.get("kernel") == target_kernel]
    matrices = sorted({r["matrix"] for r in sub})
    n_tot = len(matrices)
    if n_tot < 2:
        return

    by_m = {(r["matrix"], r["method"]): r for r in sub}
    present_methods = [
        meth for meth in METHOD_ORDER
        if any((m, meth) in by_m for m in matrices)
    ]
    if not present_methods:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.1), gridspec_kw={"wspace": 0.26})

    # Collect max finite speedup for clean x-axis grid
    all_sp = [
        pfloat(by_m[(m, meth)].get("speedup_vs_orig_csr32"))
        for m in matrices for meth in present_methods
        if (m, meth) in by_m and by_m[(m, meth)].get("kernel_status") == "OK"
    ]
    all_sp = [v for v in all_sp if not math.isnan(v) and math.isfinite(v) and v > 0]
    if not all_sp:
        plt.close(fig)
        return
    sp_max = max(2.5, min(float(np.percentile(all_sp, 98)) * 1.15, 10.0))
    tau_grid = np.linspace(0.5, sp_max, 250)

    # Panel A: Speedup Survival Curve (% of all N matrices achieving >= tau speedup)
    ax1.axvline(1.0, color="#888888", linestyle="--", linewidth=0.8, zorder=1)
    for meth in present_methods:
        st = METHOD_STYLE[meth]
        vals = []
        for m in matrices:
            r = by_m.get((m, meth))
            if r and r.get("kernel_status") == "OK":
                v = pfloat(r.get("speedup_vs_orig_csr32"))
                vals.append(v if (not math.isnan(v) and math.isfinite(v)) else 0.0)
            else:
                vals.append(0.0)
        arr = np.array(vals)
        surv = [100.0 * np.mean(arr >= t) for t in tau_grid]
        ax1.plot(tau_grid, surv, color=st["color"], linestyle=st["ls"],
                 linewidth=st["lw"], label=st["label"], zorder=3 if "HALO" in meth else 2)

    ax1.set_xlim(0.5, sp_max)
    ax1.set_ylim(-2, 104)
    ax1.set_xlabel("Speedup Threshold $\\tau$ vs. Unreordered cuSPARSE-CSR (×)")
    ax1.set_ylabel(f"Matrices Achieving $\\geq \\tau$ (%, $N={n_tot}$)")
    ax1.set_title(f"(a) {KERNEL_PRETTY.get(target_kernel, target_kernel)} Speedup Profile", loc="left", fontweight="bold")
    ax1.yaxis.grid(True, linestyle=":", color="#e2e8f0", linewidth=0.7)
    ax1.set_axisbelow(True)

    # Panel B: Amortization Break-Even CDF (% of all N matrices breaking even within <= I iters)
    iter_grid = np.logspace(1, 5, 250)
    ax2.axvline(100, color="#94a3b8", linestyle=":", linewidth=1.0, zorder=1)
    ax2.axvline(1000, color="#64748b", linestyle="--", linewidth=1.0, zorder=1)
    ax2.text(112, 3, "100", fontsize=9.5, color="#475569", ha="left")
    ax2.text(1120, 3, "1,000", fontsize=9.5, color="#475569", ha="left")

    for meth in present_methods:
        st = METHOD_STYLE[meth]
        vals = []
        for m in matrices:
            r = by_m.get((m, meth))
            if r and r.get("kernel_status") == "OK":
                v = pfloat(r.get("breakeven_iters_vs_csr32"))
                vals.append(v if (not math.isnan(v) and v > 0) else float("inf"))
            else:
                vals.append(float("inf"))
        arr = np.array(vals)
        cdf = [100.0 * np.mean(arr <= it) for it in iter_grid]
        ax2.plot(iter_grid, cdf, color=st["color"], linestyle=st["ls"],
                 linewidth=st["lw"], zorder=3 if "HALO" in meth else 2)

    ax2.set_xscale("log")
    ax2.set_xlim(10, 1e5)
    ax2.set_ylim(-2, 104)
    ax2.set_xlabel("SpMM Iterations $I$ (log scale)")
    ax2.set_ylabel(f"Matrices Amortized Within $\\leq I$ Iters (%, $N={n_tot}$)")
    ax2.set_title("(b) End-to-End Amortization CDF (Reorder + Convert)")
    ax2.yaxis.grid(True, linestyle=":", color="#dddddd", linewidth=0.6)
    ax2.set_axisbelow(True)

    handles, labels = ax1.get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels,
            loc="upper center", bbox_to_anchor=(0.5, 1.07),
            ncol=min(5, len(handles)), frameon=False, handletextpad=0.4, columnspacing=1.1,
        )

    out_base = out_dir / f"corpus_profile_amortization_{target_kernel}"
    fig.savefig(out_base.with_suffix(".pdf"))
    fig.savefig(out_base.with_suffix(".png"))
    plt.close(fig)
    print(f"[plot] Saved {out_base.with_suffix('.pdf')} and .png")


def plot_corpus_geomean_summary(rows: list[dict[str, str]], out_dir: Path) -> None:
    """Two-panel Cleveland dot-plot of Geometric-Mean Speedups across kernels and methods."""
    kernels_same = [
        ("cusparse_bsr8_fp32", "BSR-8 (FP32)"),
        ("accspmm", "AccSpMM (TF32)"),
        ("dtc_spmm", "DTC-SpMM (TF32)"),
        ("flashsparse_8x8", "FS-8×8 (FP16)"),
        ("cusparse_csr_fp32", "CSR (FP32)"),
        ("aspt", "ASpT (FP32)"),
    ]
    kernels_csr = [
        ("accspmm", "AccSpMM (TF32)"),
        ("flashsparse_8x8", "FS-8×8 (FP16)"),
        ("cusparse_csr_fp32", "CSR (FP32)"),
        ("dtc_spmm", "DTC-SpMM (TF32)"),
    ]
    present_same = [
        (k, lbl) for k, lbl in kernels_same
        if any(r.get("kernel") == k and r.get("kernel_status") == "OK" for r in rows)
    ]
    present_csr = [
        (k, lbl) for k, lbl in kernels_csr
        if any(r.get("kernel") == k and r.get("kernel_status") == "OK" for r in rows)
    ]
    present_methods = [
        m for m in METHOD_ORDER
        if any(r.get("method") == m and r.get("kernel_status") == "OK" for r in rows)
    ]
    if not present_same or not present_methods:
        return

    n_mats = len({r["matrix"] for r in rows})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"wspace": 0.44})
    n_m = len(present_methods)
    offsets = np.linspace(-0.28, 0.28, n_m) if n_m > 1 else np.array([0.0])

    for ax, klist, col, title, xlabel in [
        (ax1, present_same, "speedup_vs_orig_same",
         f"(a) Same-Kernel Speedup ($N={n_mats}$)",
         "GM Speedup vs. Unreordered Same Kernel (×)"),
        (ax2, present_csr, "speedup_vs_orig_csr32",
         f"(b) End-to-End vs. Orig. CSR ($N={n_mats}$)",
         "GM Speedup vs. Unreordered CSR (×)"),
    ]:
        y = np.arange(len(klist))
        ax.axvline(1.0, color="#888888", linestyle="--", linewidth=0.8, zorder=1)
        for mi, meth in enumerate(present_methods):
            st = METHOD_STYLE[meth]
            xs, ys = [], []
            for ki, (kern, _) in enumerate(klist):
                vals = [
                    pfloat(r.get(col))
                    for r in rows
                    if r.get("method") == meth and r.get("kernel") == kern and r.get("kernel_status") == "OK"
                ]
                gm = geomean(vals)
                if not math.isnan(gm):
                    xs.append(gm)
                    ys.append(ki + offsets[mi])
            if xs:
                lbl = st["label"] if ax is ax1 else None
                scatter_styled(ax, xs, ys, st, size=46, label=lbl)
                for xi, yi in zip(xs, ys):
                    ax.plot([1.0, xi], [yi, yi], color=st["color"], alpha=0.28, linewidth=1.2, zorder=2)
        ax.set_yticks(y)
        ax.set_yticklabels([lbl for _, lbl in klist])
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.set_title(title, pad=8)
        ax.xaxis.grid(True, linestyle=":", color="#dddddd", linewidth=0.6)
        ax.set_axisbelow(True)

    handles, labels = ax1.get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels,
            loc="upper center", bbox_to_anchor=(0.5, 1.07),
            ncol=min(5, len(handles)), frameon=False, handletextpad=0.35, columnspacing=1.0,
        )

    out_base = out_dir / "corpus_geomean_summary"
    fig.savefig(out_base.with_suffix(".pdf"))
    fig.savefig(out_base.with_suffix(".png"))
    plt.close(fig)
    print(f"[plot] Saved {out_base.with_suffix('.pdf')} and .png")


def plot_bsr_density_memory(rows: list[dict[str, str]], out_dir: Path) -> None:
    """Block density (delta_8x8) vs. BSR-8 SpMM speedup & memory footprint ratio."""
    bsr_rows = [r for r in rows if r.get("kernel") == "cusparse_bsr8_fp32" and r.get("block_density")]
    csr_mem = {
        r["matrix"]: pfloat(r.get("format_mem_mb"))
        for r in rows
        if r.get("kernel") == "cusparse_csr_fp32" and r.get("method") == "Original" and r.get("kernel_status") == "OK"
    }
    if not bsr_rows:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9), gridspec_kw={"wspace": 0.28})

    for meth in ["Original"] + METHOD_ORDER:
        sub = [r for r in bsr_rows if r.get("method") == meth]
        if not sub:
            continue
        st = METHOD_STYLE[meth]
        ok1 = [
            (pfloat(r.get("block_density")), pfloat(r.get("speedup_vs_orig_csr32")))
            for r in sub if r.get("kernel_status") == "OK"
        ]
        ok1 = [(d, s) for d, s in ok1 if not (math.isnan(d) or math.isnan(s))]
        if ok1:
            scatter_styled(ax1, [p[0] for p in ok1], [p[1] for p in ok1], st, size=36, label=st["label"])
        ok2 = [
            (pfloat(r.get("block_density")), pfloat(r.get("format_mem_mb")) / csr_mem[r["matrix"]])
            for r in sub
            if r["matrix"] in csr_mem and csr_mem[r["matrix"]] > 0
        ]
        ok2 = [(d, mr) for d, mr in ok2 if not (math.isnan(d) or math.isnan(mr) or mr <= 0)]
        if ok2:
            scatter_styled(ax2, [p[0] for p in ok2], [p[1] for p in ok2], st, size=36)

    ax1.axhline(1.0, color="#888888", linestyle="--", linewidth=0.8)
    ax1.set_xlabel(r"BSR $8\times 8$ Block Density $\delta_{8\times 8}$")
    ax1.set_ylabel("BSR-8 FP32 Speedup vs. Orig CSR (×)")
    ax1.set_title("(a) Block Density Drives BSR SpMM Speedup")

    ax2.axhline(1.0, color="#888888", linestyle="--", linewidth=0.8)
    ax2.set_yscale("log")
    ax2.set_xlabel(r"BSR $8\times 8$ Block Density $\delta_{8\times 8}$")
    ax2.set_ylabel("BSR-8 / CSR Memory Ratio (log, $<1$ saves RAM)")
    ax2.set_title("(b) BSR-8 Memory Footprint vs. CSR")

    handles, labels = ax1.get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels,
            loc="upper center", bbox_to_anchor=(0.5, 1.09),
            ncol=min(5, len(handles)), frameon=False, handletextpad=0.35, columnspacing=1.0,
        )

    out_base = out_dir / "bsr_density_memory_pareto"
    fig.savefig(out_base.with_suffix(".pdf"))
    fig.savefig(out_base.with_suffix(".png"))
    plt.close(fig)
    print(f"[plot] Saved {out_base.with_suffix('.pdf')} and .png")


def write_latex_tables(rows: list[dict[str, str]], out_dir: Path) -> None:
    """Generate both a compact corpus summary table and a full per-matrix appendix table."""
    matrices = sorted({r["matrix"] for r in rows})
    idx = {(r["matrix"], r["method"], r["kernel"]): r for r in rows}

    # 1. Compact Corpus Summary Table (geomean speedups, median I*, % amortized <= 100/1000)
    present_methods = [m for m in METHOD_ORDER if any(r.get("method") == m for r in rows)]
    sum_lines = [
        "% Auto-generated by scripts/plot_spmm_amortization.py",
        "% Requires \\usepackage{booktabs}",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{Aggregate GPU SpMM speedup (geometric mean vs. unreordered cuSPARSE-CSR FP32) and end-to-end amortization break-even ($I^\\star$ charging $T_{{\\text{{reord}}}} + T_{{\\text{{conv}}}}$) across $N={len(matrices)}$ matrices on NVIDIA H200 ($N_{{\\text{{cols}}}}=256$).}}",
        "\\label{tab:spmm-corpus-summary}",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Method & Med. $T_{\\text{reord}}$ (ms) & GM CSR-32 & GM FS-8x8 & GM DTC & GM AccSpMM & Med. $I^\\star_{\\text{FS8}}$ & $\\le 100$ it. & $\\le 1000$ it. \\\\",
        "\\midrule",
    ]

    for meth in present_methods:
        reords = [
            pfloat(idx[(m, meth, "cusparse_csr_fp32")].get("reorder_ms"))
            for m in matrices
            if (m, meth, "cusparse_csr_fp32") in idx and idx[(m, meth, "cusparse_csr_fp32")].get("reorder_status") == "OK"
        ]
        reords = [v for v in reords if not math.isnan(v)]
        med_r = f"{np.median(reords):,.0f}" if reords else "--"

        def gm_str(kern: str) -> str:
            vals = [
                pfloat(idx[(m, meth, kern)].get("speedup_vs_orig_csr32"))
                for m in matrices
                if (m, meth, kern) in idx and idx[(m, meth, kern)].get("kernel_status") == "OK"
            ]
            gm = geomean(vals)
            return f"{gm:.2f}$\\times$" if not math.isnan(gm) else "--"

        be_all = []
        for m in matrices:
            r = idx.get((m, meth, "flashsparse_8x8"))
            if r and r.get("kernel_status") == "OK":
                v = pfloat(r.get("breakeven_iters_vs_csr32"))
                be_all.append(v if (not math.isnan(v) and v > 0) else float("inf"))
            else:
                be_all.append(float("inf"))
        fin_be = [v for v in be_all if math.isfinite(v)]
        med_be = f"{int(np.median(fin_be)):,}" if fin_be else "$\\infty$"
        pct100 = f"{100.0 * sum(1 for v in be_all if v <= 100) / max(1, len(be_all)):.0f}\\%"
        pct1k = f"{100.0 * sum(1 for v in be_all if v <= 1000) / max(1, len(be_all)):.0f}\\%"
        lbl = METHOD_STYLE[meth]["label"].replace("_", "\\_")
        sum_lines.append(
            f"{lbl} & {med_r} & {gm_str('cusparse_csr_fp32')} & {gm_str('flashsparse_8x8')} & "
            f"{gm_str('dtc_spmm')} & {gm_str('accspmm')} & {med_be} & {pct100} & {pct1k} \\\\"
        )

    sum_lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ]
    sum_path = out_dir / "spmm_amortization_summary.tex"
    sum_path.write_text("\n".join(sum_lines))
    print(f"[table] Saved {sum_path}")

    # 2. Full Per-Matrix Table (Appendix / Deep-Dive)
    def fmt_ms(r: dict[str, str] | None) -> str:
        if not r:
            return "--"
        st = r.get("kernel_status", "")
        if st != "OK":
            return st.replace("_", "\\_") if st else "--"
        v = pfloat(r.get("spmm_median_ms"))
        return f"{v:.2f}" if not math.isnan(v) else "--"

    def fmt_be(r: dict[str, str] | None) -> str:
        if not r:
            return "--"
        if r.get("kernel_status") != "OK":
            return r.get("kernel_status", "--").replace("_", "\\_")
        raw = r.get("breakeven_iters_vs_csr32", "")
        if raw == "inf":
            return "$\\infty$"
        if not raw:
            return "--"
        try:
            return f"{int(float(raw)):,}"
        except ValueError:
            return raw

    lines = [
        "% Auto-generated by scripts/plot_spmm_amortization.py",
        "% Requires \\usepackage{booktabs} (and \\usepackage{longtable} for >15 matrices)",
        "",
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\caption{Per-matrix GPU SpMM latency (ms), BSR-8 density ($\\delta_{8\\times 8}$), reordering time ($T_{\\text{reord}}$), and end-to-end break-even iterations ($I^\\star$ vs. unreordered cuSPARSE-CSR FP32, charging $T_{\\text{reord}}+T_{\\text{conv}}$) on NVIDIA H200 ($N=256$).}",
        "\\label{tab:spmm-amortization}",
        "\\begin{tabular}{llrrrrrrrrr}",
        "\\toprule",
        "Matrix & Method & $T_{\\text{reord}}$ (ms) & $\\delta_{8\\times 8}$ & CSR-32 & BSR8-32 & FS-8x8 & DTC & AccSpMM & $I^\\star_{\\text{FS8}}$ & $I^\\star_{\\text{Acc}}$ \\\\",
        "\\midrule",
    ]
    for mi, mat in enumerate(matrices):
        short_m = SHORT_MAT_NAMES.get(mat, mat).replace("_", "\\_")
        for meth in ["Original"] + METHOD_ORDER:
            r_bsr = idx.get((mat, meth, "cusparse_bsr8_fp32"))
            r_csr = idx.get((mat, meth, "cusparse_csr_fp32"))
            ref = r_bsr or r_csr
            if not ref:
                continue
            reord_st = ref.get("reorder_status", "")
            reord_v = pfloat(ref.get("reorder_ms"))
            reord_s = reord_st if reord_st != "OK" else (f"{reord_v:.1f}" if not math.isnan(reord_v) else "--")
            dens_v = pfloat(r_bsr.get("block_density")) if r_bsr else float("nan")
            dens_s = f"{dens_v:.3f}" if not math.isnan(dens_v) else "--"
            m_lbl = meth.replace("_", "\\_")
            r_fs8 = idx.get((mat, meth, "flashsparse_8x8"))
            r_acc = idx.get((mat, meth, "accspmm"))
            lines.append(
                f"{short_m} & {m_lbl} & {reord_s} & {dens_s} & "
                f"{fmt_ms(r_csr)} & {fmt_ms(r_bsr)} & {fmt_ms(r_fs8)} & "
                f"{fmt_ms(idx.get((mat, meth, 'dtc_spmm')))} & {fmt_ms(r_acc)} & "
                f"{fmt_be(r_fs8)} & {fmt_be(r_acc)} \\\\"
            )
        if mi + 1 < len(matrices):
            lines.append("\\midrule")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ]
    tex_path = out_dir / "spmm_amortization_tables.tex"
    tex_path.write_text("\n".join(lines))
    print(f"[table] Saved {tex_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Plot GPU SpMM speedup & amortization break-even")
    ap.add_argument("--csv-dir", type=str, default="results/spmm_amortization",
                    help="Directory containing per-matrix CSVs")
    ap.add_argument("--csv", type=str, default="",
                    help="Optional single CSV file (overrides --csv-dir)")
    ap.add_argument("--n-cols", type=int, default=256,
                    help="Dense B column count to plot (default: 256)")
    ap.add_argument("--exclude-dense", action="store_true",
                    help="Exclude trivially dense matrices (nnz/(rows*cols) >= 0.50)")
    ap.add_argument("--out-dir", type=str, default="plots/spmm_amortization",
                    help="Output directory for PDF/PNG figures and LaTeX tables")
    args = ap.parse_args()

    setup_tufte_rc()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_paths = [Path(args.csv)] if args.csv else sorted(Path(args.csv_dir).glob("*.csv"))
    rows = load_rows(csv_paths, n_cols=args.n_cols, exclude_dense=args.exclude_dense)
    if not rows:
        print("No matching rows found to plot.")
        return 1

    for kern in ("flashsparse_8x8", "accspmm", "dtc_spmm", "cusparse_bsr8_fp32", "aspt", "cusparse_csr_fp32"):
        if any(r.get("kernel") == kern and r.get("kernel_status") == "OK" for r in rows):
            plot_per_matrix_speedup_amortization(rows, kern, out_dir)
            plot_corpus_profile_and_amortization_cdf(rows, kern, out_dir)

    plot_corpus_geomean_summary(rows, out_dir)
    plot_bsr_density_memory(rows, out_dir)
    write_latex_tables(rows, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
