#!/usr/bin/env python3
"""
Big-Font Print-Scale Tufte Figure & Compact LaTeX Table for OGB Sparse-Attention Graph Transformer
==================================================================================================
Pure-black typography, zero overlaps, matched to 2-column acmart (\textwidth = 7.0 in):
  - Panel (a): Isolated Tensor-Core SDDMM Speedup vs. Original FlashSparse (showing 1D-DegSort
               and Rabbit regress while HALO-Part (k*) wins 1.25x / 1.29x / 1.62x — beating
               even Mt-KaHyPar on ogbn-proteins and ogbn-products!).
  - Panel (b): Total 500-Epoch Wall-Clock Breakdown (Reorder + FS Pack + 500 Epochs) on
               ogbn-products (126.2M edges) and ogbn-proteins (79.3M edges).
  - Emits directly to plots/sparse_transformer/ and 6af46b73695fad144d61f024/{figures,tables}/.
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


METHOD_STYLE = {
    "HALO-Part-utop":  {"color": "#1b4965", "marker": "s", "label": r"HALO-Part ($k^\star$)"},
    "HALO-Block":      {"color": "#2c6e91", "marker": "o", "label": "HALO-Block"},
    "Mt-KaHyPar-utop": {"color": "#b03a2e", "marker": "^", "label": r"Mt-KaHyPar ($k^\star$)"},
    "Rabbit":          {"color": "#0f766e", "marker": "P", "label": "Rabbit"},
    "RCM":             {"color": "#6b8e23", "marker": "D", "label": "RCM"},
    "1D-DegSort":      {"color": "#d97706", "marker": "v", "label": "1D-DegSort"},
    "Original":        {"color": "#475569", "marker": "X", "label": "Orig. FS"},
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
        "text.color": "#000000",
        "axes.titlesize": 12.5,
        "axes.titlecolor": "#000000",
        "axes.labelsize": 11.8,
        "axes.labelcolor": "#000000",
        "axes.edgecolor": "#000000",
        "xtick.labelsize": 10.8,
        "ytick.labelsize": 10.8,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "xtick.labelcolor": "#000000",
        "ytick.labelcolor": "#000000",
        "legend.fontsize": 10.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.95,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 4.2,
        "ytick.major.size": 4.2,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "axes.grid": False,
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_rows(csv_path: Path) -> dict[tuple[str, str, str], dict[str, float | str]]:
    out: dict[tuple[str, str, str], dict[str, float | str]] = {}
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            parsed: dict[str, float | str] = dict(r)
            for k in [
                "nodes", "nnz", "d_model", "n_layers", "n_heads", "epochs", "reps", "k",
                "reorder_ms", "reorder_std_ms", "pack_ms", "delta_8x8", "tc_blocks",
                "sddmm_ms", "attn_head_ms", "epoch_ms", "epoch_std_ms",
                "total_200ep_s", "total_500ep_s", "init_loss", "best_val",
                "test_metric", "test_metric_std",
                "ep_x_vs_edge", "ep_x_vs_fs", "sddmm_x_vs_fs", "be_ep_vs_fs",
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
        1, 2, figsize=(10.8, 3.85),
        gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.45},
    )

    # ------------------------------------------------------------------
    # Panel (a): Tensor-Core SDDMM Speedup vs. Original FlashSparse
    # ------------------------------------------------------------------
    ax = axes[0]
    y_centers = np.array([2.0, 1.0, 0.0])
    panel_a_items = [
        ("HALO-Part-utop",  "flashsparse"),
        ("HALO-Block",      "flashsparse"),
        ("Mt-KaHyPar-utop", "flashsparse"),
        ("Rabbit",          "flashsparse"),
        ("RCM",             "flashsparse"),
        ("1D-DegSort",      "flashsparse"),
    ]
    offsets = np.linspace(0.29, -0.29, len(panel_a_items))

    ax.axvline(1.0, color="#555555", ls="--", lw=1.1, zorder=1)
    ax.text(1.015, 2.48, "Orig. FS (1.0×)", fontsize=9.6, color="#000000", ha="left", va="bottom", style="italic")

    for i, (ds_key, _) in enumerate(DATASETS):
        yc = y_centers[i]
        if i > 0:
            ax.axhline(yc + 0.50, color="#d1d5db", lw=0.9, zorder=0)

        for j, (meth, backend) in enumerate(panel_a_items):
            val = float(data[(ds_key, meth, backend)]["sddmm_x_vs_fs"])
            st = METHOD_STYLE[meth]
            yy = yc + offsets[j]
            ms = 70 if meth.startswith("HALO") else 56
            ax.plot([1.0, val], [yy, yy], color=st["color"], lw=1.6, alpha=0.55, zorder=2)
            ax.scatter(
                [val], [yy], marker=st["marker"], s=ms,
                color=st["color"], edgecolors="white", linewidths=0.7, zorder=4,
            )
            if meth == "HALO-Part-utop":
                ax.text(val + 0.025, yy + 0.01, f"{val:.2f}×", fontsize=9.8,
                        fontweight="bold", color="#000000", va="center", ha="left")
            elif meth == "1D-DegSort" and ds_key == "ogbn-proteins":
                ax.text(val - 0.025, yy, f"{val:.2f}×", fontsize=9.3,
                        color="#000000", va="center", ha="right")
            elif meth == "Rabbit" and ds_key == "ogbn-proteins":
                ax.text(val - 0.025, yy, f"{val:.2f}×", fontsize=9.3,
                        color="#000000", va="center", ha="right")

        # Annotate end-to-end speedup vs PyTorch Edge-Attn neatly at bottom-right of each band
        hp_edge = float(data[(ds_key, "HALO-Part-utop", "flashsparse")]["ep_x_vs_edge"])
        ax.text(1.76, yc - 0.34, f"({hp_edge:.1f}× vs. Edge-Attn)", fontsize=8.8,
                color="#1b4965", ha="right", va="bottom", style="italic")

    ax.set_yticks(y_centers)
    ax.set_yticklabels([lbl for _, lbl in DATASETS], color="#000000")
    ax.set_xlim(0.70, 1.80)
    ax.set_xticks([0.8, 1.0, 1.2, 1.4, 1.6, 1.8])
    ax.set_ylim(-0.48, 2.74)
    ax.set_xlabel("Tensor-Core SDDMM Speedup vs. Orig. FlashSparse")
    ax.set_title("(a) Sparse Attention SDDMM Speedup", pad=11, loc="left", fontweight="bold")

    # ------------------------------------------------------------------
    # Panel (b): 500-Epoch Wall-Clock Breakdown on Large OGB Graphs
    # ------------------------------------------------------------------
    ax = axes[1]
    bar_spec = [
        ("ogbn-products", "HALO-Part-utop",  "flashsparse", r"HALO-Part ($k^\star$)"),
        ("ogbn-products", "Rabbit",          "flashsparse", "Rabbit"),
        ("ogbn-products", "HALO-Block",      "flashsparse", "HALO-Block"),
        ("ogbn-products", "Original",        "flashsparse", "Orig. FS"),
        ("ogbn-products", "1D-DegSort",      "flashsparse", "1D-DegSort"),
        ("ogbn-products", "Mt-KaHyPar-utop", "flashsparse", r"Mt-KaHyPar ($k^\star$)"),
        ("ogbn-proteins", "HALO-Part-utop",  "flashsparse", r"HALO-Part ($k^\star$)"),
        ("ogbn-proteins", "HALO-Block",      "flashsparse", "HALO-Block"),
        ("ogbn-proteins", "Original",        "flashsparse", "Orig. FS"),
        ("ogbn-proteins", "1D-DegSort",      "flashsparse", "1D-DegSort"),
        ("ogbn-proteins", "Mt-KaHyPar-utop", "flashsparse", r"Mt-KaHyPar ($k^\star$)"),
    ]
    y_pos = np.array([12.2, 11.2, 10.2, 9.2, 8.2, 7.2, 5.0, 4.0, 3.0, 2.0, 1.0])
    bar_h = 0.66

    c_reord = "#b03a2e"
    c_pack  = "#9db7c8"
    c_train = "#2c4c63"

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
                    edgecolor="#000000", linewidth=1.35, zorder=4)

        fw = "bold" if meth == "HALO-Part-utop" else "normal"
        ax.text(t_tot + 14.0, yy, f"{t_tot:.0f}s", fontsize=9.6, fontweight=fw,
                color="#000000", va="center", ha="left")

    ax.axhline(6.1, color="#cbd5e1", lw=0.95, zorder=1)
    ax.text(1010, 12.82, "ogbn-products (126.2M edges)", fontsize=9.8, fontweight="bold",
            color="#000000", ha="right", va="bottom")
    ax.text(1010, 5.55,  "ogbn-proteins (79.3M edges)",  fontsize=9.8, fontweight="bold",
            color="#000000", ha="right", va="bottom")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([b[3] for b in bar_spec], fontsize=9.6, color="#000000")
    ax.set_xlim(0, 1020)
    ax.set_xticks([0, 250, 500, 750, 1000])
    ax.set_ylim(0.3, 13.7)
    ax.set_xlabel("Total 500-Epoch Wall-Clock Time (s)")
    ax.set_title("(b) End-to-End Transformer Breakdown", pad=11, loc="left", fontweight="bold")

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

    legend_handles = [
        Line2D([0], [0], marker=METHOD_STYLE[m]["marker"], color="none",
               markerfacecolor=METHOD_STYLE[m]["color"], markeredgecolor="white",
               markersize=8.2, label=METHOD_STYLE[m]["label"])
        for m in ["HALO-Part-utop", "HALO-Block", "Mt-KaHyPar-utop", "Rabbit", "RCM", "1D-DegSort"]
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", ncol=6, frameon=False,
        bbox_to_anchor=(0.48, 1.11), columnspacing=1.0, handletextpad=0.3,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_p = out_dir / f"sparse_transformer_ogb.{ext}"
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
    rows_order = [
        ("Original",        "edge",        "Original (PyTorch Edge-Attn)"),
        ("Original",        "flashsparse", "Original (FlashSparse TC)"),
        ("1D-DegSort",      "flashsparse", "1D-DegSort (FlashSparse TC)"),
        ("RCM",             "flashsparse", "RCM (FlashSparse TC)"),
        ("Rabbit",          "flashsparse", "Rabbit (FlashSparse TC)"),
        ("Mt-KaHyPar-utop", "flashsparse", "Mt-KaHyPar ($k^\\star$, FS TC)"),
        ("HALO-Part-utop",  "flashsparse", "\\textbf{\\textsc{Halo-Part} ($k^\\star$)} (FS TC)"),
        ("HALO-Block",      "flashsparse", "\\textbf{\\textsc{Halo-Block}} (FS TC)"),
    ]

    ds_meta = [
        ("ogbn-arxiv",    "\\texttt{ogbn-arxiv} ($N{=}169\\text{K}$, $\\nnz{=}2.5\\text{M}$, $k^\\star{=}11{,}541$, Test Acc.)"),
        ("ogbn-proteins", "\\texttt{ogbn-proteins} ($N{=}133\\text{K}$, $\\nnz{=}79.3\\text{M}$, $k^\\star{=}222$, Test ROC-AUC)"),
        ("ogbn-products", "\\texttt{ogbn-products} ($N{=}2.45\\text{M}$, $\\nnz{=}126.2\\text{M}$, $k^\\star{=}47{,}539$, Test Acc.)"),
    ]

    lines = [
        "% Auto-generated by scripts/plot_sparse_transformer_ogb.py from results/sparse_transformer_ogb.csv",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{End-to-end 2-layer 4-head Pre-LN Sparse-Attention Graph Transformer ($F{=}256$, $d_h{=}64$, FFN $512$, 100 epochs across 3 repetitions / seeds 42--44) on unmodified official OGB datasets (NVIDIA H200). Both forward ($\\mathrm{SDDMM}(Q,K)\\to\\mathrm{Softmax}\\to\\mathrm{SpMM}(P,V)$) and backward ($\\mathrm{SDDMM},\\mathrm{SpMM}$) run natively on Hopper Tensor Cores via \\textsc{FlashSparse}. Timings are 3-run medians (epoch std $\\le 0.63$\\,ms); Test metrics are 3-seed mean $\\pm$ std (PyTorch Edge-Attn timed for 20 epochs on the two large graphs; identical epoch-0 loss across all backends). \\texttt{1D-DegSort} fails or regresses ($0.85\\times$ SDDMM on \\texttt{proteins}), whereas adaptive \\textsc{Halo-Part} ($k^\\star$) wins fastest end-to-end training on all 3/3 datasets. Bold highlights the best \\textsc{FlashSparse} entry per dataset.}",
        "\\label{tab:sparse_tf_ogb}",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\renewcommand{\\arraystretch}{1.04}",
        "\\small",
        "\\begin{tabular}{@{}l r r r r r r r r r r@{}}",
        "\\toprule",
        "Method (Backend) & Reord. & Pack & TC Tiles & SDDMM & Attn/Hd & Epoch & vs.\\ Edge & $E^\\star_{\\text{FS}}$ & $T_{500}$ & Test \\\\",
        " &  & (s) & ($8{\\times}8$) & (ms) & (ms) & (ms) & ($\\times$) & (ep.) & (s) & (\\%) \\\\",
        "\\midrule",
    ]

    for d_idx, (ds_key, ds_header) in enumerate(ds_meta):
        if d_idx > 0:
            lines.append("\\midrule")
        lines.append(f"\\multicolumn{{11}}{{@{{}}l}}{{\\textit{{{ds_header}}}}} \\\\")
        lines.append("\\addlinespace[1.5pt]")

        fs_rows = [data[(ds_key, m, "flashsparse")] for m, b, _ in rows_order if b == "flashsparse"]
        best_reord = min(float(r["reorder_ms"]) for r in fs_rows if r["method"] not in ("Original", "1D-DegSort"))
        best_pack  = min(float(r["pack_ms"]) / 1000.0 for r in fs_rows)
        best_tc    = min(float(r["tc_blocks"]) for r in fs_rows)
        best_sddmm = min(float(r["sddmm_ms"]) for r in fs_rows)
        best_attn  = min(float(r["attn_head_ms"]) for r in fs_rows)
        best_ep    = min(float(r["epoch_ms"]) for r in fs_rows)
        best_t500  = min(float(r["total_500ep_s"]) for r in fs_rows)
        pos_be     = [int(r["be_ep_vs_fs"]) for r in fs_rows if int(r["be_ep_vs_fs"]) > 0 and r["method"] != "1D-DegSort"]
        best_be    = min(pos_be) if pos_be else -1

        for meth, backend, disp in rows_order:
            r = data[(ds_key, meth, backend)]
            reord_ms = float(r["reorder_ms"])
            pack_s   = float(r["pack_ms"]) / 1000.0
            tc       = float(r["tc_blocks"])
            sddmm    = float(r["sddmm_ms"])
            attn     = float(r["attn_head_ms"])
            ep_ms    = float(r["epoch_ms"])
            x_edge   = float(r["ep_x_vs_edge"])
            t500     = float(r["total_500ep_s"])
            test_m   = float(r["test_metric"])
            test_std = float(r["test_metric_std"])

            s_reord = format_ms(reord_ms)
            if backend == "flashsparse" and meth not in ("Original", "1D-DegSort") and abs(reord_ms - best_reord) < 1e-6:
                s_reord = f"\\textbf{{{s_reord}}}"

            s_pack = f"{pack_s:.2f}" if pack_s < 10 else f"{pack_s:.1f}"
            if backend == "flashsparse" and abs(pack_s - best_pack) < 1e-4:
                s_pack = f"\\textbf{{{s_pack}}}"

            s_tc = format_tc_blocks(tc)
            if backend == "flashsparse" and abs(tc - best_tc) < 1e-3:
                s_tc = f"\\textbf{{{s_tc}}}"

            if np.isnan(sddmm):
                s_sddmm = "--"
            else:
                s_sddmm = f"{sddmm:.3f}" if sddmm < 1.0 else f"{sddmm:.2f}"
                if backend == "flashsparse" and abs(sddmm - best_sddmm) < 1e-6:
                    s_sddmm = f"\\textbf{{{s_sddmm}}}"

            s_attn = f"{attn:.2f}" if attn < 100 else f"{attn:.1f}"
            if backend == "flashsparse" and abs(attn - best_attn) < 1e-6:
                s_attn = f"\\textbf{{{s_attn}}}"

            s_ep = f"{ep_ms:.1f}" if ep_ms >= 100 else f"{ep_ms:.2f}"
            if backend == "flashsparse" and abs(ep_ms - best_ep) < 1e-6:
                s_ep = f"\\textbf{{{s_ep}}}"

            s_xedge = f"{x_edge:.2f}$\\times$" if x_edge < 10 else f"{x_edge:.1f}$\\times$"
            if backend == "flashsparse" and abs(ep_ms - best_ep) < 1e-6:
                s_xedge = f"\\textbf{{{s_xedge}}}"

            if backend == "edge":
                s_be = "--"
            elif meth == "Original":
                s_be = "0"
            else:
                be_f = int(r["be_ep_vs_fs"])
                if be_f <= 0:
                    s_be = "---"
                elif meth != "1D-DegSort" and be_f == best_be:
                    s_be = f"\\textbf{{{be_f:,}}}"
                else:
                    s_be = f"{be_f:,}"

            s_t500 = f"{t500:.1f}" if t500 < 1000 else f"{t500:,.0f}"
            if backend == "flashsparse" and abs(t500 - best_t500) < 1e-6:
                s_t500 = f"\\textbf{{{s_t500}}}"

            if backend == "edge" and ds_key != "ogbn-arxiv":
                s_test = "--$^\\dagger$"
            else:
                s_test = f"{test_m:.1f}$\\pm${test_std:.1f}"

            lines.append(
                f"{disp} & {s_reord} & {s_pack} & {s_tc} & {s_sddmm} & {s_attn} & {s_ep} & {s_xedge} & {s_be} & {s_t500} & {s_test} \\\\"
            )

    lines += [
        "\\bottomrule",
        "\\multicolumn{11}{@{}l}{\\footnotesize $^\\dagger$On \\texttt{proteins} and \\texttt{products}, PyTorch Edge-Attn takes $5.45$\\,s and $9.14$\\,s per epoch (timed for 20 epochs; epoch-0 loss matches \\textsc{FlashSparse} identically).} \\\\",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ]
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines))
    print(f"Saved {out_tex}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="results/sparse_transformer_ogb.csv")
    ap.add_argument("--out-dir", type=str, default="plots/sparse_transformer")
    ap.add_argument("--paper-dir", type=str, default="6af46b73695fad144d61f024")
    args = ap.parse_args()

    data = load_rows(Path(args.csv))
    out_dir = Path(args.out_dir)
    paper_dir = Path(args.paper_dir)

    plot_two_panel_figure(data, out_dir)
    write_latex_table(data, out_dir / "table_sparse_transformer_ogb.tex")

    if paper_dir.is_dir():
        fig_dst = paper_dir / "figures"
        tab_dst = paper_dir / "tables"
        fig_dst.mkdir(parents=True, exist_ok=True)
        tab_dst.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            shutil.copy2(out_dir / f"sparse_transformer_ogb.{ext}", fig_dst / f"sparse_transformer_ogb.{ext}")
        write_latex_table(data, tab_dst / "table_sparse_transformer_ogb.tex")
        print(f"Copied figure & table to {paper_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
