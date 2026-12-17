#!/usr/bin/env python3
"""
Minimalist Tufte Scaling Figure & LaTeX Table for 5 A* GNN/GT Benchmarks.
Matches plot_gnn_ogb.py house style verbatim (DejaVu Serif, muted palette,
flat un-hatched horizontal stacked bars, zero text boxes, zero floating badges).
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "6af46b73695fad144d61f024"
FIG_DIR = PAPER_DIR / "figures"
TAB_DIR = PAPER_DIR / "tables"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.85,
    "axes.labelcolor": "#000000",
    "text.color": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Exact palette from plot_gnn_ogb.py
C_HALO_PART = "#1b4965"
C_HALO_BLK  = "#2c6e91"
C_RABBIT    = "#0f766e"
C_MTK_UTOP  = "#b03a2e"

# Exact stacked-bar palette from plot_gnn_ogb.py Panel (b)
C_BAR_REORD = "#b03a2e"
C_BAR_PACK  = "#a3b8c9"
C_BAR_TRAIN = "#264660"


def load_csv(path: Path) -> list[dict]:
    with path.open("r") as f:
        return list(csv.DictReader(f))


def build_figure() -> None:
    ogb_rows = load_csv(ROOT / "results" / "sparse_transformer_ogb.csv")
    lg_rows = load_csv(ROOT / "results" / "large_gnn_gt_gpu.csv")
    reord_rows = load_csv(ROOT / "results" / "large_gnn_gt_reorder.csv")

    ds_order = [
        ("ogbn-arxiv",     "arxiv\n(169K)"),
        ("ogbn-proteins",  "proteins\n(133K)"),
        ("ogbn-products",  "products\n(2.45M)"),
        ("AmazonProducts", "AmazonProd.\n(1.57M)"),
        ("IGB-medium",     "IGB-med.\n(10.0M)"),
    ]

    def get_reord_s(ds_name: str, method: str) -> float:
        for r in reord_rows:
            if r["dataset"] == ds_name and r["method"] == method:
                return float(r["reorder_ms"]) / 1000.0
        for r in ogb_rows:
            if r["dataset"] == ds_name and r["method"] == method and r["backend"] == "flashsparse":
                return float(r["reorder_ms"]) / 1000.0
        return float("nan")

    def get_lg(ds_name: str, model: str, method: str, bk: str = "flashsparse") -> dict:
        for r in lg_rows:
            if r["dataset"] == ds_name and r["model"] == model and r["method"] == method and r["backend"] == bk:
                return r
        raise KeyError((ds_name, model, method, bk))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.85), gridspec_kw={"width_ratios": [1.0, 1.18]})
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel (a): Clean log-scale Reordering Time across 5 A* Benchmarks
    # ------------------------------------------------------------------
    x_idx = np.arange(len(ds_order))
    series = [
        (r"Mt-KaHyPar ($k^\star$)", [get_reord_s(d, "Mt-KaHyPar-utop") for d, _ in ds_order], C_MTK_UTOP,  "^", "-",  2.0),
        ("Rabbit",                  [get_reord_s(d, "Rabbit")          for d, _ in ds_order], C_RABBIT,    "P", "--", 1.5),
        (r"HALO-Part ($k^\star$)",  [get_reord_s(d, "HALO-Part-utop")  for d, _ in ds_order], C_HALO_PART, "s", "-",  2.1),
        ("HALO-Block",              [get_reord_s(d, "HALO-Block")      for d, _ in ds_order], C_HALO_BLK,  "o", ":",  1.6),
    ]

    for lbl, vals, col, mk, ls, lw in series:
        ax1.plot(x_idx, vals, marker=mk, linestyle=ls, linewidth=lw, markersize=5.5,
                 color=col, markeredgecolor="white", markeredgewidth=0.45, label=lbl, zorder=4)

    # Quiet direct end-point numbers on IGB-medium only (clean Tufte margin labels)
    y_mtk_end = series[0][1][-1]
    y_hp_end  = series[2][1][-1]
    ax1.text(4.12, y_mtk_end, "1,104 s", va="center", ha="left", fontsize=9.0, color=C_MTK_UTOP)
    ax1.text(4.12, y_hp_end * 1.05, "4.4 s", va="center", ha="left", fontsize=9.0, fontweight="bold", color=C_HALO_PART)

    ax1.set_yscale("log")
    ax1.set_xlim(-0.25, 4.92)
    ax1.set_ylim(0.018, 12000)
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([lbl for _, lbl in ds_order], fontsize=9.0)
    ax1.set_ylabel("Reordering Time (s)")
    ax1.set_title("(a) Reordering Scaling (No Timeout)", fontweight="bold", pad=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.tick_params(direction="out", length=3.5, width=0.8)
    ax1.tick_params(which="minor", length=0)
    ax1.grid(axis="y", linestyle="-", linewidth=0.4, color="#e2e8f0", zorder=0)
    ax1.legend(frameon=False, fontsize=8.8, loc="upper left", ncol=2, columnspacing=0.9, handlelength=1.8)

    # ------------------------------------------------------------------
    # Panel (b): Clean Horizontal Stacked Bars (matching plot_gnn_ogb.py)
    # Top block: AmazonProducts AGNN (264.3M edges)
    # Bottom block: IGB-medium GT (10.0M nodes, 130.0M edges)
    # ------------------------------------------------------------------
    bar_specs = [
        ("HALO-Part-utop",  r"HALO-Part ($k^\star$)"),
        ("Rabbit",          "Rabbit"),
        ("Original",        "Orig. FS"),
        ("Mt-KaHyPar-k64",  r"Mt-KaHyPar ($k{=}64$)"),
        ("Mt-KaHyPar-utop", r"Mt-KaHyPar ($k^\star$)"),
    ]

    blocks = [
        ("AmazonProducts", "agnn", "AmazonProducts — AGNN (264.3M edges)"),
        ("IGB-medium",     "gt",   "IGB-medium — GT (10.0M nodes, 130.0M edges)"),
    ]

    y_positions = []
    y_labels = []
    bar_h = 0.62
    gap_between_blocks = 1.35

    cur_y = 0.0
    block_top_ys = []
    for bi, (ds_n, mod, hdr) in enumerate(reversed(blocks)):
        # Order bottom-to-top inside each block: MtK(k*) at bottom, HALO-Part at top
        rows_b = []
        for meth, disp in bar_specs:
            r = get_lg(ds_n, mod, meth)
            re_s = float(r["reorder_ms"]) / 1000.0
            pk_s = float(r["pack_ms"]) / 1000.0
            tr_s = 500.0 * float(r["epoch_ms"]) / 1000.0
            tot_s = re_s + pk_s + tr_s
            rows_b.append((meth, disp, re_s, pk_s, tr_s, tot_s))
        rows_b.sort(key=lambda t: -t[5])  # longest at bottom, fastest (HALO) at top

        for meth, disp, re_s, pk_s, tr_s, tot_s in rows_b:
            ax2.barh(cur_y, re_s, height=bar_h, color=C_BAR_REORD, edgecolor="none", zorder=3)
            ax2.barh(cur_y, pk_s, left=re_s, height=bar_h, color=C_BAR_PACK, edgecolor="none", zorder=3)
            ax2.barh(cur_y, tr_s, left=re_s + pk_s, height=bar_h, color=C_BAR_TRAIN, edgecolor="none", zorder=3)
            is_hero = (meth == "HALO-Part-utop")
            ax2.text(tot_s + 24, cur_y, f"{tot_s:,.0f} s", va="center", ha="left",
                     fontsize=9.0, fontweight=("bold" if is_hero else "normal"),
                     color=(C_HALO_PART if is_hero else "#222222"))
            y_positions.append(cur_y)
            y_labels.append(disp)
            cur_y += 1.0

        block_top_ys.append((cur_y - 0.35, hdr))
        if bi == 0:
            ax2.axhline(cur_y + 0.12, color="#cbd5e1", linewidth=0.7, zorder=1)
            cur_y += gap_between_blocks

    for ty, hdr in block_top_ys:
        ax2.text(1920, ty, hdr, ha="right", va="bottom", fontsize=9.0, fontweight="bold", color="#111111")

    ax2.set_yticks(y_positions)
    ax2.set_yticklabels(y_labels, fontsize=9.0)
    ax2.set_xlim(0, 1980)
    ax2.set_ylim(-0.65, cur_y + 0.25)
    ax2.set_xlabel("Total 500-Epoch Wall-Clock Time (s)")
    ax2.set_title("(b) End-to-End Breakdown (FlashSparse)", fontweight="bold", pad=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.tick_params(direction="out", length=3.5, width=0.8)

    leg_handles = [
        Patch(facecolor=C_BAR_REORD, label="Reorder"),
        Patch(facecolor=C_BAR_PACK,  label="FS Pack"),
        Patch(facecolor=C_BAR_TRAIN, label="500 Epochs"),
    ]
    ax2.legend(handles=leg_handles, frameon=False, fontsize=8.8, loc="lower right",
               bbox_to_anchor=(1.0, 0.56), handlelength=1.1, handletextpad=0.5)

    plt.tight_layout(w_pad=1.8)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "large_gnn_gt_scaling.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "large_gnn_gt_scaling.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved clean Tufte {FIG_DIR / 'large_gnn_gt_scaling.pdf'} and .png")


def fmt_reord(ms: float) -> str:
    if ms == 0:
        return "--"
    if ms < 1000:
        return f"{ms:.0f}\\,ms"
    if ms < 10000:
        return f"{ms/1000:.2f}\\,s"
    return f"{ms/1000:.1f}\\,s"


def fmt_be(be_s: str) -> str:
    if not be_s or be_s == "":
        return "--"
    v = int(be_s)
    if v == 0:
        return "0"
    if v < 0:
        return "---"
    return f"{v:,}"


def build_latex_table() -> None:
    lg_rows = load_csv(ROOT / "results" / "large_gnn_gt_gpu.csv")
    reord_rows = load_csv(ROOT / "results" / "large_gnn_gt_reorder.csv")
    rmap = {(r["dataset"], r["method"]): r for r in reord_rows}

    def get_row(ds: str, mod: str, meth: str, bk: str) -> dict:
        for r in lg_rows:
            if r["dataset"] == ds and r["model"] == mod and r["method"] == meth and r["backend"] == bk:
                return r
        raise KeyError((ds, mod, meth, bk))

    methods_display = [
        ("Original",        "native",      "Original (PyTorch Native)"),
        ("Original",        "flashsparse", "Original (FlashSparse TC)"),
        ("1D-DegSort",      "flashsparse", "1D-DegSort (FS TC)"),
        ("RCM",             "flashsparse", "RCM (FS TC)"),
        ("Rabbit",          "flashsparse", "Rabbit (FS TC)"),
        ("Mt-KaHyPar-k64",  "flashsparse", "Mt-KaHyPar ($k{=}64$, FS TC)"),
        ("Mt-KaHyPar-utop", "flashsparse", "Mt-KaHyPar ($k^\\star$, FS TC)"),
        ("HALO-Block",      "flashsparse", "\\textbf{\\textsc{Halo-Block}} (FS TC)"),
        ("HALO-Part-utop",  "flashsparse", "\\textbf{\\textsc{Halo-Part} ($k^\\star$)} (FS TC)"),
    ]

    lines = [
        "% Auto-generated by scripts/plot_large_gnn_gt_scaling.py from results/large_gnn_gt_gpu.csv",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Large-scale grounded A* GNN and Graph Transformer benchmarks on \\texttt{AmazonProducts} ($N{=}1.57\\text{M}$, $\\nnz{=}264.3\\text{M}$, $k^\\star{=}9{,}325$; GraphSAINT~\\cite{zeng2020graphsaint} / FlashSparse~\\cite{shi2025flashsparse}) and \\texttt{IGB-medium} ($N{=}10.0\\text{M}$, $\\nnz{=}130.0\\text{M}$, $k^\\star{=}769{,}261$; IGB~\\cite{khatua2023igb} / FlashSparse) on NVIDIA H200 (143\\,GB HBM3e), with \\emph{no timeout} on Mt-KaHyPar. Models: 3-layer GCN~\\cite{kipf2017gcn}, 3-layer pure-TC AGNN~\\cite{thekumparampil2018agnn,shi2025flashsparse}, and 2-layer 4-head Sparse-Attention Graph Transformer (GT). On \\texttt{IGB-medium}, every reordering preserves exact test accuracy ($69.71$--$69.79\\%$ GCN; $71.04\\%$ GT). Bold marks the best \\textsc{FlashSparse} entry per block.}",
        "\\label{tab:large_gnn_gt}",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\renewcommand{\\arraystretch}{1.03}",
        "\\footnotesize",
        "\\begin{tabular}{@{}l r r r | r r r | r r r | r r r@{}}",
        "\\toprule",
        " & & & & \\multicolumn{3}{c|}{\\textbf{GCN} (3L SpMM)} & \\multicolumn{3}{c|}{\\textbf{AGNN} (3L Pure-TC)} & \\multicolumn{3}{c}{\\textbf{GT} (2L 4H Sparse Attn)} \\\\",
        "Method (Backend) & Reord. & RSS & $\\delta_{8\\times 8}$ & Ep. & $E^\\star_{\\text{FS}}$ & $T_{500}$ & Ep. & HBM & $T_{500}$ & Ep. & $E^\\star_{\\text{FS}}$ & $T_{500}$ \\\\",
        " & (64T) & (GB) & ($\\%$) & (ms) & (ep.) & (s) & (ms) & (GB) & (s) & (ms) & (ep.) & (s) \\\\",
    ]

    for ds, ds_hdr in [
        ("AmazonProducts", "\\texttt{AmazonProducts} ($N{=}1.57\\text{M}$, $\\nnz{=}264.3\\text{M}$, $k^\\star{=}9{,}325$, $F{=}200$, $C{=}107$)"),
        ("IGB-medium",     "\\texttt{IGB-medium} ($N{=}10.0\\text{M}$, $\\nnz{=}130.0\\text{M}$, $k^\\star{=}769{,}261$, $F{=}1024$, $C{=}19$; Test Acc.: GCN $69.7\\%$, GT $71.04\\%$)"),
    ]:
        lines.append("\\midrule")
        lines.append(f"\\multicolumn{{13}}{{@{{}}l}}{{\\textit{{{ds_hdr}}}}} \\\\")
        lines.append("\\addlinespace[1.5pt]")

        fs_meths = [m for m, bk, _ in methods_display if bk == "flashsparse"]
        best_gcn_ep  = min(float(get_row(ds, "gcn",  m, "flashsparse")["epoch_ms"])    for m in fs_meths)
        best_gcn_t5  = min(float(get_row(ds, "gcn",  m, "flashsparse")["total_500ep_s"]) for m in fs_meths)
        best_agnn_ep = min(float(get_row(ds, "agnn", m, "flashsparse")["epoch_ms"])    for m in fs_meths)
        best_agnn_t5 = min(float(get_row(ds, "agnn", m, "flashsparse")["total_500ep_s"]) for m in fs_meths)
        best_agnn_gb = min(float(get_row(ds, "agnn", m, "flashsparse")["peak_gpu_gb"]) for m in fs_meths)
        best_gt_ep   = min(float(get_row(ds, "gt",   m, "flashsparse")["epoch_ms"])    for m in fs_meths)
        best_gt_t5   = min(float(get_row(ds, "gt",   m, "flashsparse")["total_500ep_s"]) for m in fs_meths)
        best_delta   = max(float(rmap[(ds, m)]["delta_8x8"]) for m in fs_meths)

        for meth, bk_tag, disp in methods_display:
            bk_gcn  = "csr" if bk_tag == "native" else "flashsparse"
            bk_attn = "edge" if bk_tag == "native" else "flashsparse"
            rg = get_row(ds, "gcn",  meth, bk_gcn)
            ra = get_row(ds, "agnn", meth, bk_attn)
            rt = get_row(ds, "gt",   meth, bk_attn)
            rm = rmap[(ds, meth)]

            reord_s = fmt_reord(float(rm["reorder_ms"])) if bk_tag != "native" else "--"
            rss_v = float(rm["peak_rss_gb"])
            rss_s = f"{rss_v:.1f}" if (bk_tag != "native" and rss_v > 0.01) else "--"
            d_v = float(rm["delta_8x8"])
            d_s = f"{d_v*100:.2f}"
            if bk_tag == "flashsparse" and abs(d_v - best_delta) < 1e-6:
                d_s = f"\\textbf{{{d_s}}}"

            def bfmt(val: float, best: float, fmt: str) -> str:
                s = format(val, fmt)
                if bk_tag == "flashsparse" and abs(val - best) <= 0.051:
                    return f"\\textbf{{{s}}}"
                return s

            g_ep = bfmt(float(rg["epoch_ms"]), best_gcn_ep, ".1f")
            g_be = fmt_be(rg["be_ep_vs_fs"]) if bk_tag != "native" else "--"
            g_t5 = bfmt(float(rg["total_500ep_s"]), best_gcn_t5, ",.1f")

            a_ep = bfmt(float(ra["epoch_ms"]), best_agnn_ep, ",.1f")
            a_gb = bfmt(float(ra["peak_gpu_gb"]), best_agnn_gb, ".1f")
            a_t5 = bfmt(float(ra["total_500ep_s"]), best_agnn_t5, ",.1f")

            t_ep = bfmt(float(rt["epoch_ms"]), best_gt_ep, ",.1f")
            t_be = fmt_be(rt["be_ep_vs_fs"]) if bk_tag != "native" else "--"
            t_t5 = bfmt(float(rt["total_500ep_s"]), best_gt_t5, ",.1f")

            lines.append(
                f"{disp} & {reord_s} & {rss_s} & {d_s} & {g_ep} & {g_be} & {g_t5} & {a_ep} & {a_gb} & {a_t5} & {t_ep} & {t_be} & {t_t5} \\\\"
            )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ])
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    out = TAB_DIR / "table_large_gnn_gt.tex"
    out.write_text("\n".join(lines))
    print(f"Saved {out}")


if __name__ == "__main__":
    build_figure()
    build_latex_table()
