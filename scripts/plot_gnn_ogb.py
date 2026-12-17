#!/usr/bin/env python3
"""
Big-Font Print-Scale Tufte Figure & Compact LaTeX Booktabs Table for OGB GNN Training
=====================================================================================
Designed specifically for 2-column acmart/sigconf (\textwidth = 7.0 in):
  - Canvas 10.2 x 3.85 in with 11.5-13.5 pt typography -> renders at crisp 8.0-9.5 pt
    body-matched font size in 2-column PDF (zero microscopic labels, zero overlaps).
  - Two clean Tufte panels:
      (a) End-to-End 3-Layer GCN Epoch Speedup vs. Original PyTorch CSR
      (b) 500-Epoch Wall-Clock Breakdown (Reorder + FS Pack + Train) on
          ogbn-products (126M edges) and ogbn-proteins (79M edges)
  - Emits directly to plots/gnn_ogb/ and 6af46b73695fad144d61f024/{figures,tables}/.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


# Muted Tufte palette aligned with paper palette & plot_spmm_amortization.py
METHOD_STYLE = {
    "HALO-Part-utop":  {"color": "#1b4965", "marker": "s", "label": r"HALO-Part ($k^\star$)"},
    "HALO-Block":      {"color": "#2c6e91", "marker": "o", "label": "HALO-Block"},
    "Rabbit":          {"color": "#0f766e", "marker": "P", "label": "Rabbit"},
    "RCM":             {"color": "#6b8e23", "marker": "D", "label": "RCM"},
    "Mt-KaHyPar-utop": {"color": "#b03a2e", "marker": "^", "label": r"Mt-KaHyPar ($k^\star$)"},
    "Original":        {"color": "#64748b", "marker": "X", "label": "Orig. FlashSparse"},
}

DATASETS = [
    ("ogbn-arxiv",    "ogbn-arxiv\n(169K, 2.5M)"),
    ("ogbn-proteins", "ogbn-proteins\n(133K, 79.3M)"),
    ("ogbn-products", "ogbn-products\n(2.45M, 126.2M)"),
]


def setup_tufte_rc() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
        "font.size": 11.5,
        "axes.titlesize": 12.5,
        "axes.labelsize": 11.5,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10.2,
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
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
    })


def load_rows(csv_path: Path) -> dict[tuple[str, str, str], dict[str, float | str]]:
    out: dict[tuple[str, str, str], dict[str, float | str]] = {}
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            parsed: dict[str, float | str] = dict(r)
            for k in [
                "nodes", "nnz", "hid_dim", "epochs", "reps", "k", "reorder_ms", "reorder_std_ms",
                "pack_ms", "nnzb_8x8", "delta_8x8", "tc_blocks", "spmm_256_ms", "spmm_256_std_ms",
                "epoch_ms", "epoch_std_ms", "total_200ep_s", "total_500ep_s", "init_loss", "final_loss",
                "best_val", "best_val_std", "test_metric", "test_metric_std",
                "spmm_x_vs_fs", "ep_x_vs_fs", "ep_x_vs_csr", "be_ep_vs_fs", "be_ep_vs_csr",
            ]:
                if k in r and r[k] not in ("", "nan", "NaN"):
                    parsed[k] = float(r[k])
                else:
                    parsed[k] = float("nan")
            out[(r["dataset"], r["method"], r["backend"])] = parsed
    return out


def plot_two_panel_figure(data: dict[tuple[str, str, str], dict], out_dir: Path) -> None:
    setup_tufte_rc()
    fig, axes = plt.subplots(
        1, 2, figsize=(10.6, 3.65),
        gridspec_kw={"width_ratios": [1.05, 1.12], "wspace": 0.44},
    )

    # ------------------------------------------------------------------
    # Panel (a): End-to-End 3-Layer GCN Epoch Speedup vs. Original PyTorch CSR
    # ------------------------------------------------------------------
    ax = axes[0]
    y_centers = np.array([2.0, 1.0, 0.0])
    panel_a_items = [
        ("HALO-Part-utop",  "flashsparse"),
        ("HALO-Block",      "flashsparse"),
        ("Mt-KaHyPar-utop", "flashsparse"),
        ("Rabbit",          "flashsparse"),
        ("RCM",             "flashsparse"),
        ("Original",        "flashsparse"),
        ("HALO-Block",      "csr"),
    ]
    offsets = np.linspace(0.30, -0.30, len(panel_a_items))

    ax.axvline(1.0, color="#94a3b8", ls="--", lw=1.05, zorder=1)
    ax.text(1.04, 2.46, "Orig. CSR", fontsize=9.5, color="#475569", ha="left", va="bottom")

    for i, (ds_key, _) in enumerate(DATASETS):
        yc = y_centers[i]
        if i > 0:
            ax.axhline(yc + 0.50, color="#e2e8f0", lw=0.9, zorder=0)

        # Dotted vertical marker at Original FlashSparse within each dataset band
        fs_orig = float(data[(ds_key, "Original", "flashsparse")]["ep_x_vs_csr"])
        ax.plot([fs_orig, fs_orig], [yc - 0.36, yc + 0.36], color="#cbd5e1", ls=":", lw=1.2, zorder=1)

        for j, (meth, backend) in enumerate(panel_a_items):
            val = float(data[(ds_key, meth, backend)]["ep_x_vs_csr"])
            st = METHOD_STYLE[meth]
            yy = yc + offsets[j]
            if backend == "csr":
                ax.plot([1.0, val], [yy, yy], color=st["color"], lw=1.2, alpha=0.6, ls=":", zorder=2)
                ax.scatter(
                    [val], [yy], marker="o", s=56,
                    facecolors="white", edgecolors=st["color"], linewidths=1.8, zorder=4,
                )
                if ds_key == "ogbn-products":
                    ax.text(val + 0.07, yy - 0.01, f"{val:.2f}×", fontsize=9.3,
                            color=st["color"], va="center", ha="left")
            else:
                ms = 64 if meth.startswith("HALO") else 52
                ax.plot([1.0, val], [yy, yy], color=st["color"], lw=1.45, alpha=0.50, zorder=2)
                ax.scatter(
                    [val], [yy], marker=st["marker"], s=ms,
                    color=st["color"], edgecolors="white", linewidths=0.6, zorder=4,
                )
                if meth == "HALO-Part-utop" and ds_key in ("ogbn-proteins", "ogbn-products"):
                    ax.text(val + 0.07, yy + 0.01, f"{val:.2f}×", fontsize=9.8,
                            fontweight="bold", color=st["color"], va="center", ha="left")
                elif ds_key == "ogbn-proteins" and meth == "Rabbit":
                    ax.text(val - 0.09, yy, f"{val:.2f}×", fontsize=9.2,
                            color=st["color"], va="center", ha="right",
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.8), zorder=5)

    ax.set_yticks(y_centers)
    ax.set_yticklabels([lbl for _, lbl in DATASETS])
    ax.set_xlim(0.84, 3.68)
    ax.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    ax.set_ylim(-0.48, 2.74)
    ax.set_xlabel("End-to-End Epoch Speedup vs. Orig. CSR")
    ax.set_title("(a) 3-Layer GCN Epoch Speedup", pad=11, loc="left", fontweight="bold")

    # ------------------------------------------------------------------
    # Panel (b): 500-Epoch Wall-Clock Breakdown on Large OGB Graphs
    # ------------------------------------------------------------------
    ax = axes[1]
    bar_spec = [
        ("ogbn-products", "HALO-Part-utop",  "flashsparse", r"HALO-Part ($k^\star$)"),
        ("ogbn-products", "Rabbit",          "flashsparse", "Rabbit"),
        ("ogbn-products", "HALO-Block",      "flashsparse", "HALO-Block"),
        ("ogbn-products", "Original",        "flashsparse", "Orig. FS"),
        ("ogbn-products", "Mt-KaHyPar-utop", "flashsparse", r"Mt-KaHyPar ($k^\star$)"),
        ("ogbn-proteins", "HALO-Part-utop",  "flashsparse", r"HALO-Part ($k^\star$)"),
        ("ogbn-proteins", "HALO-Block",      "flashsparse", "HALO-Block"),
        ("ogbn-proteins", "Original",        "flashsparse", "Orig. FS"),
        ("ogbn-proteins", "Rabbit",          "flashsparse", "Rabbit"),
        ("ogbn-proteins", "Mt-KaHyPar-utop", "flashsparse", r"Mt-KaHyPar ($k^\star$)"),
    ]
    y_pos = np.array([10.5, 9.55, 8.60, 7.65, 6.70, 4.45, 3.50, 2.55, 1.60, 0.65])
    bar_h = 0.64

    c_reord = "#b03a2e"   # crimson accent: reordering
    c_pack  = "#9db7c8"   # muted slate-blue: FlashSparse packing
    c_train = "#2c4c63"   # deep slate: 500 training epochs

    for idx, (ds_key, meth, backend, _) in enumerate(bar_spec):
        row = data[(ds_key, meth, backend)]
        t_reord = float(row["reorder_ms"]) / 1000.0
        t_pack  = float(row["pack_ms"]) / 1000.0
        t_train = 500.0 * float(row["epoch_ms"]) / 1000.0
        t_tot   = t_reord + t_pack + t_train
        yy = y_pos[idx]

        ax.barh(yy, t_reord, height=bar_h, left=0.0, color=c_reord, zorder=3)
        ax.barh(yy, t_pack,  height=bar_h, left=t_reord, color=c_pack, zorder=3)
        ax.barh(yy, t_train, height=bar_h, left=t_reord + t_pack, color=c_train, zorder=3)
        if meth == "HALO-Part-utop":
            ax.barh(yy, t_tot, height=bar_h, left=0.0, fill=False,
                    edgecolor="#1b4965", linewidth=1.35, zorder=4)

        fw = "bold" if meth == "HALO-Part-utop" else "normal"
        col_txt = "#1b4965" if meth == "HALO-Part-utop" else "#1f2937"
        ax.text(t_tot + 6.5, yy, f"{t_tot:.1f}s", fontsize=9.6, fontweight=fw,
                color=col_txt, va="center", ha="left")

    ax.axhline(5.55, color="#cbd5e1", lw=0.95, zorder=1)
    ax.text(392, 11.08, "ogbn-products (126.2M edges)", fontsize=9.8, fontweight="bold",
            color="#1f2937", ha="right", va="bottom")
    ax.text(392, 4.95,  "ogbn-proteins (79.3M edges)",  fontsize=9.8, fontweight="bold",
            color="#1f2937", ha="right", va="bottom")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([b[3] for b in bar_spec], fontsize=9.8)
    ax.set_xlim(0, 400)
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.set_ylim(0.0, 11.95)
    ax.set_xlabel("Total 500-Epoch Wall-Clock Time (s)")
    ax.set_title("(b) End-to-End Breakdown (FlashSparse)", pad=11, loc="left", fontweight="bold")

    seg_handles = [
        Patch(facecolor=c_reord, label="Reorder"),
        Patch(facecolor=c_pack,  label="FS Pack"),
        Patch(facecolor=c_train, label="500 Epochs"),
    ]
    ax.legend(
        handles=seg_handles, loc="lower right", frameon=False,
        fontsize=9.4, handlelength=1.15, handletextpad=0.45, labelspacing=0.3,
        bbox_to_anchor=(1.01, 0.01),
    )

    # Top shared legend for Panel (a) in 2 neat balanced rows (or 1 crisp row)
    legend_handles = [
        Line2D([0], [0], marker=METHOD_STYLE["HALO-Part-utop"]["marker"], color="none",
               markerfacecolor=METHOD_STYLE["HALO-Part-utop"]["color"], markeredgecolor="white",
               markersize=8.2, label=METHOD_STYLE["HALO-Part-utop"]["label"]),
        Line2D([0], [0], marker=METHOD_STYLE["HALO-Block"]["marker"], color="none",
               markerfacecolor=METHOD_STYLE["HALO-Block"]["color"], markeredgecolor="white",
               markersize=8.2, label="HALO-Block (FS)"),
        Line2D([0], [0], marker="o", color="none",
               markerfacecolor="white", markeredgecolor=METHOD_STYLE["HALO-Block"]["color"],
               markeredgewidth=1.8, markersize=7.5, label="HALO-Block (CSR)"),
        Line2D([0], [0], marker=METHOD_STYLE["Rabbit"]["marker"], color="none",
               markerfacecolor=METHOD_STYLE["Rabbit"]["color"], markeredgecolor="white",
               markersize=8.2, label="Rabbit"),
        Line2D([0], [0], marker=METHOD_STYLE["RCM"]["marker"], color="none",
               markerfacecolor=METHOD_STYLE["RCM"]["color"], markeredgecolor="white",
               markersize=7.8, label="RCM"),
        Line2D([0], [0], marker=METHOD_STYLE["Mt-KaHyPar-utop"]["marker"], color="none",
               markerfacecolor=METHOD_STYLE["Mt-KaHyPar-utop"]["color"], markeredgecolor="white",
               markersize=8.2, label=METHOD_STYLE["Mt-KaHyPar-utop"]["label"]),
        Line2D([0], [0], marker=METHOD_STYLE["Original"]["marker"], color="none",
               markerfacecolor=METHOD_STYLE["Original"]["color"], markeredgecolor="white",
               markersize=7.8, label="Orig. FS"),
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", ncol=4, frameon=False,
        bbox_to_anchor=(0.48, 1.15), columnspacing=1.2, handletextpad=0.35, labelspacing=0.3,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_p = out_dir / f"gnn_ogb_end2end.{ext}"
        fig.savefig(out_p, bbox_inches="tight", dpi=300)
        print(f"Saved {out_p}")
    plt.close(fig)


def format_ms(ms: float) -> str:
    if ms == 0.0:
        return "--"
    if ms >= 10000.0:
        return f"{ms/1000.0:.1f}\\,s"
    if ms >= 1000.0:
        return f"{ms/1000.0:.2f}\\,s"
    return f"{ms:.1f}\\,ms"


def format_tc_blocks(n: float) -> str:
    if n <= 0:
        return "--"
    if n >= 1e6:
        return f"{n/1e6:.2f}M"
    return f"{n/1e3:.1f}K"


def write_latex_table(data: dict[tuple[str, str, str], dict], out_tex: Path) -> None:
    """Emit compact publication-grade booktabs LaTeX table for 2-column acmart."""
    rows_order = [
        ("Original",        "csr",         "Original (PyTorch CSR)"),
        ("HALO-Block",      "csr",         "\\textsc{Halo-Block} (PyTorch CSR)"),
        ("Original",        "flashsparse", "Original (FlashSparse)"),
        ("RCM",             "flashsparse", "RCM (FlashSparse)"),
        ("Rabbit",          "flashsparse", "Rabbit (FlashSparse)"),
        ("Mt-KaHyPar-utop", "flashsparse", "Mt-KaHyPar ($k^\\star$, FS)"),
        ("HALO-Part-utop",  "flashsparse", "\\textbf{\\textsc{Halo-Part} ($k^\\star$)} (FS)"),
        ("HALO-Block",      "flashsparse", "\\textbf{\\textsc{Halo-Block}} (FS)"),
    ]

    ds_meta = [
        ("ogbn-arxiv",    "\\texttt{ogbn-arxiv} ($N{=}169\\text{K}$, $\\nnz{=}2.5\\text{M}$, $k^\\star{=}11{,}541$, Test Acc.)"),
        ("ogbn-proteins", "\\texttt{ogbn-proteins} ($N{=}133\\text{K}$, $\\nnz{=}79.3\\text{M}$, $k^\\star{=}222$, Test ROC-AUC)"),
        ("ogbn-products", "\\texttt{ogbn-products} ($N{=}2.45\\text{M}$, $\\nnz{=}126.2\\text{M}$, $k^\\star{=}47{,}539$, Test Acc.)"),
    ]

    lines = [
        "% Auto-generated by scripts/plot_gnn_ogb.py from results/gnn_ogb_halo_benchmark.csv",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{End-to-end 3-layer full-batch GCN training ($F{=}256$, 200 epochs, 3 repetitions / seeds 42--44) on unmodified official Open Graph Benchmark datasets (NVIDIA H200). Timings are 3-run medians (SpMM std $\\le 0.005$\\,ms, epoch std $\\le 0.07$\\,ms); Test metrics are mean $\\pm$ std across 3 independent seeds. Symmetric node reordering ($P\\hat{A}P^\\top, PX, Py$) preserves exact mathematical equivalence (identical initial loss and statistically indistinguishable test quality) while reducing FlashSparse $8{\\times}8$ Tensor-Core tiles and accelerating both packing and per-epoch training. Break-even $E^\\star$ is measured against Original FlashSparse (or Original CSR for \\textsc{Halo-Block} CSR); ``---'' denotes a slowdown. Bold highlights the best FlashSparse entry per dataset.}",
        "\\label{tab:gnn_ogb}",
        "\\setlength{\\tabcolsep}{3.8pt}",
        "\\renewcommand{\\arraystretch}{1.04}",
        "\\small",
        "\\begin{tabular}{@{}l r r r r r r r r r r@{}}",
        "\\toprule",
        "Method (Backend) & Reord. & Pack & $\\delta_{8\\times 8}$ & TC Tiles & SpMM & Epoch & vs.\\ CSR & $E^\\star$ & $T_{500}$ & Test \\\\",
        " &  & (s) &  & ($8{\\times}8$) & (ms) & (ms) & ($\\times$) & (ep.) & (s) & (\\%) \\\\",
        "\\midrule",
    ]

    for d_idx, (ds_key, ds_header) in enumerate(ds_meta):
        if d_idx > 0:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{11}}{{@{{}}l}}{{\\textit{{{ds_header}}}}} \\\\")
        lines.append("\\addlinespace[1.5pt]")

        fs_rows = [data[(ds_key, m, "flashsparse")] for m, b, _ in rows_order if b == "flashsparse"]
        best_reord = min(float(r["reorder_ms"]) for r in fs_rows if r["method"] != "Original")
        best_pack  = min(float(r["pack_ms"]) / 1000.0 for r in fs_rows)
        best_d8    = max(float(r["delta_8x8"]) for r in fs_rows)
        best_tc    = min(float(r["tc_blocks"]) for r in fs_rows)
        best_spmm  = min(float(r["spmm_256_ms"]) for r in fs_rows)
        best_ep    = min(float(r["epoch_ms"]) for r in fs_rows)
        best_t500  = min(float(r["total_500ep_s"]) for r in fs_rows)
        pos_be     = [int(r["be_ep_vs_fs"]) for r in fs_rows if int(r["be_ep_vs_fs"]) > 0]
        best_be    = min(pos_be) if pos_be else -1

        for meth, backend, disp in rows_order:
            r = data[(ds_key, meth, backend)]
            reord_ms = float(r["reorder_ms"])
            pack_s   = float(r["pack_ms"]) / 1000.0
            d8       = float(r["delta_8x8"])
            tc       = float(r["tc_blocks"])
            spmm_ms  = float(r["spmm_256_ms"])
            ep_ms    = float(r["epoch_ms"])
            x_csr    = float(r["ep_x_vs_csr"])
            t500     = float(r["total_500ep_s"])
            test_m   = float(r["test_metric"])
            test_std = float(r.get("test_metric_std", float("nan")))

            s_reord = format_ms(reord_ms)
            if backend == "flashsparse" and meth != "Original" and abs(reord_ms - best_reord) < 1e-6:
                s_reord = f"\\textbf{{{s_reord}}}"

            s_pack = f"{pack_s:.2f}" if pack_s < 10 else f"{pack_s:.1f}"
            if backend == "flashsparse" and abs(pack_s - best_pack) < 1e-4:
                s_pack = f"\\textbf{{{s_pack}}}"

            s_d8 = f"{d8:.4f}"
            if backend == "flashsparse" and abs(d8 - best_d8) < 1e-7:
                s_d8 = f"\\textbf{{{s_d8}}}"

            s_tc = format_tc_blocks(tc)
            if backend == "flashsparse" and abs(tc - best_tc) < 1e-3:
                s_tc = f"\\textbf{{{s_tc}}}"

            s_spmm = f"{spmm_ms:.3f}" if spmm_ms < 1.0 else f"{spmm_ms:.2f}"
            if backend == "flashsparse" and abs(spmm_ms - best_spmm) < 1e-6:
                s_spmm = f"\\textbf{{{s_spmm}}}"

            s_ep = f"{ep_ms:.2f}" if ep_ms < 100.0 else f"{ep_ms:.1f}"
            if backend == "flashsparse" and abs(ep_ms - best_ep) < 1e-6:
                s_ep = f"\\textbf{{{s_ep}}}"

            s_xcsr = f"{x_csr:.2f}$\\times$"
            if backend == "flashsparse" and abs(ep_ms - best_ep) < 1e-6:
                s_xcsr = f"\\textbf{{{s_xcsr}}}"

            if backend == "csr" and meth == "Original":
                s_be = "--"
            elif backend == "csr":
                be_c = int(r["be_ep_vs_csr"])
                s_be = f"{be_c:,}$^\\dagger$" if be_c > 0 else "---"
            elif meth == "Original":
                s_be = "0"
            else:
                be_f = int(r["be_ep_vs_fs"])
                if be_f <= 0:
                    s_be = "---"
                elif be_f == best_be:
                    s_be = f"\\textbf{{{be_f:,}}}"
                else:
                    s_be = f"{be_f:,}"

            s_t500 = f"{t500:.2f}" if t500 < 10 else f"{t500:.1f}"
            if backend == "flashsparse" and abs(t500 - best_t500) < 1e-6:
                s_t500 = f"\\textbf{{{s_t500}}}"

            if not np.isnan(test_std):
                s_test = f"{test_m:.1f}$\\pm${test_std:.1f}"
            else:
                s_test = f"{test_m:.2f}"
            lines.append(
                f"{disp} & {s_reord} & {s_pack} & {s_d8} & {s_tc} & {s_spmm} & {s_ep} & {s_xcsr} & {s_be} & {s_t500} & {s_test} \\\\"
            )

    lines += [
        "\\bottomrule",
        "\\multicolumn{11}{@{}l}{\\footnotesize $^\\dagger$Break-even $E^\\star$ for \\textsc{Halo-Block} (PyTorch CSR) is measured against Original (PyTorch CSR), charging reorder + CSR build.} \\\\",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ]
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines))
    print(f"Saved {out_tex}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate print-scale Tufte figure & LaTeX table for OGB GNN")
    parser.add_argument("--csv", type=str, default="results/gnn_ogb_halo_benchmark.csv")
    parser.add_argument("--out-dir", type=str, default="plots/gnn_ogb")
    parser.add_argument("--paper-dir", type=str, default="6af46b73695fad144d61f024")
    args = parser.parse_args()

    data = load_rows(Path(args.csv))
    out_dir = Path(args.out_dir)
    paper_dir = Path(args.paper_dir)

    plot_two_panel_figure(data, out_dir)
    write_latex_table(data, out_dir / "gnn_ogb_table.tex")

    if paper_dir.is_dir():
        fig_dst = paper_dir / "figures"
        tab_dst = paper_dir / "tables"
        fig_dst.mkdir(parents=True, exist_ok=True)
        tab_dst.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            shutil.copy2(out_dir / f"gnn_ogb_end2end.{ext}", fig_dst / f"gnn_ogb_end2end.{ext}")
        write_latex_table(data, tab_dst / "table_gnn_ogb.tex")
        print(f"Copied figure to {fig_dst} and wrote table to {tab_dst / 'table_gnn_ogb.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
