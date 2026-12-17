#!/usr/bin/env python3
"""
Minimalist Tufte 3-panel Empirical Complexity & Scalability Figure (Theorem 6.1).
Matches the paper's serif Tufte house style (plot_gnn_ogb.py): zero text boxes,
zero arrows, zero floating callout badges, maximum data-ink ratio.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "6af46b73695fad144d61f024" / "figures"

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

STYLES = {
    "HALO-Part-utop":  ("#1b4965", "s", "-",  2.0, r"HALO-Part ($k^\star$)"),
    "HALO-Block":      ("#2c6e91", "o", "-",  1.8, "HALO-Block"),
    "Rabbit":          ("#0f766e", "P", "--", 1.4, "Rabbit"),
    "RCM":             ("#6b8e23", "D", ":",  1.4, "RCM"),
    "Mt-KaHyPar-k64":  ("#c48b28", "v", "--", 1.5, r"Mt-KaHyPar ($k{=}64$)"),
    "Mt-KaHyPar-utop": ("#b03a2e", "^", "-",  1.9, r"Mt-KaHyPar ($k^\star$)"),
}


def style_tufte_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.5, width=0.8)
    ax.tick_params(which="minor", length=0)
    ax.grid(axis="y", linestyle="-", linewidth=0.4, color="#e2e8f0", zorder=0)


def main() -> None:
    csv_path = ROOT / "results" / "complexity_scalability.csv"
    with csv_path.open("r") as f:
        rows = list(csv.DictReader(f))

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.65))
    fig.patch.set_facecolor("white")

    sbm_n = [r for r in rows if r["sweep"] == "sweep_N" and r["graph_type"] == "sbm"]
    er_n  = [r for r in rows if r["sweep"] == "sweep_N" and r["graph_type"] == "er"]
    sbm_e = [r for r in rows if r["sweep"] == "sweep_nnz" and r["graph_type"] == "sbm"]
    er_e  = [r for r in rows if r["sweep"] == "sweep_nnz" and r["graph_type"] == "er"]

    handles, labels = [], []

    # (a) Scaling N at nnz = 16N
    ax = axes[0]
    for meth, (col, mk, ls, lw, lbl) in STYLES.items():
        pts = sorted((int(r["nodes"]), float(r["reorder_ms"]) / 1000.0)
                     for r in sbm_n if r["method"] == meth and r["status"] == "OK")
        xs = np.array([p[0] for p in pts], float)
        ys = np.array([p[1] for p in pts], float)
        h, = ax.plot(xs, ys, marker=mk, linestyle=ls, linewidth=lw, markersize=4.8,
                     color=col, markeredgecolor="white", markeredgewidth=0.4, label=lbl, zorder=4)
        handles.append(h)
        labels.append(lbl)

    er_hb = sorted((int(r["nodes"]), float(r["reorder_ms"]) / 1000.0)
                   for r in er_n if r["method"] == "HALO-Block" and r["status"] == "OK")
    h_er, = ax.plot([p[0] for p in er_hb], [p[1] for p in er_hb], linestyle=":",
                    linewidth=1.2, color="#111111", alpha=0.65, label="HALO-Block (ER)", zorder=3)
    handles.append(h_er)
    labels.append("HALO-Block (ER)")

    x_ref = np.array([1e5, 1e7])
    y_ref = 1.5e-7 * x_ref
    ax.plot(x_ref, y_ref, linestyle="--", linewidth=0.9, color="#64748b", zorder=2)
    ax.text(1.5e6, 1.5e-7 * 1.5e6 * 0.42, r"$O(N)$", fontsize=9.0, style="italic", color="#475569")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(7e-4, 3e3)
    ax.set_xlabel(r"Vertices $N$ ($\mathrm{nnz}\approx 16N$)")
    ax.set_ylabel("Reordering Time (s)")
    ax.set_title(r"(a) Scaling $N$ ($\mathrm{nnz}=\Theta(N)$)", fontweight="bold", pad=8)
    style_tufte_ax(ax)

    # (b) Scaling nnz at fixed N = 200K
    ax = axes[1]
    for meth, (col, mk, ls, lw, lbl) in STYLES.items():
        pts = sorted((int(r["nnz"]), float(r["reorder_ms"]) / 1000.0)
                     for r in sbm_e if r["method"] == meth and r["status"] == "OK")
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, linestyle=ls, linewidth=lw,
                markersize=4.8, color=col, markeredgecolor="white", markeredgewidth=0.4, zorder=4)

    er_hb_e = sorted((int(r["nnz"]), float(r["reorder_ms"]) / 1000.0)
                     for r in er_e if r["method"] == "HALO-Block" and r["status"] == "OK")
    ax.plot([p[0] for p in er_hb_e], [p[1] for p in er_hb_e], linestyle=":",
            linewidth=1.2, color="#111111", alpha=0.65, zorder=3)

    x_ref2 = np.array([1e7, 1.05e8])
    y_ref2 = 1.4e-9 * x_ref2
    ax.plot(x_ref2, y_ref2, linestyle="--", linewidth=0.9, color="#64748b", zorder=2)
    ax.text(2.2e7, 1.4e-9 * 2.2e7 * 0.40, r"$O(\mathrm{nnz})$", fontsize=9.0, style="italic", color="#475569")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-2, 6e2)
    ax.set_xlabel(r"Nonzeros $\mathrm{nnz}$ (fixed $N{=}200\mathrm{K}$)")
    ax.set_ylabel("Reordering Time (s)")
    ax.set_title(r"(b) Scaling $\mathrm{nnz}$ (Fixed $N$)", fontweight="bold", pad=8)
    style_tufte_ax(ax)

    # (c) Peak RSS vs N
    ax = axes[2]
    for meth, (col, mk, ls, lw, lbl) in STYLES.items():
        pts = sorted((int(r["nodes"]), float(r["peak_rss_gb"]))
                     for r in sbm_n if r["method"] == meth and r["status"] == "OK" and r["peak_rss_gb"] != "nan")
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, linestyle=ls, linewidth=lw,
                markersize=4.8, color=col, markeredgecolor="white", markeredgewidth=0.4, zorder=4)

    x_ref3 = np.array([1e5, 1e7])
    y_ref3 = 2.0e-7 * x_ref3
    ax.plot(x_ref3, y_ref3, linestyle="--", linewidth=0.9, color="#64748b", zorder=2)
    ax.text(1.4e6, 2.0e-7 * 1.4e6 * 0.42, r"$O(N{+}E)$", fontsize=9.0, style="italic", color="#475569")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(5e-3, 1e3)
    ax.set_xlabel(r"Vertices $N$ ($\mathrm{nnz}\approx 16N$)")
    ax.set_ylabel("Peak RSS (GB)")
    ax.set_title(r"(c) Peak Memory ($O(\mathrm{nnz}{+}KN)$)", fontweight="bold", pad=8)
    style_tufte_ax(ax)

    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.055),
               ncol=7, frameon=False, fontsize=9.3, columnspacing=0.95, handlelength=1.9)

    plt.tight_layout(rect=[0, 0, 1, 0.94], w_pad=1.5)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "complexity_scalability.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "complexity_scalability.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved clean Tufte {FIG_DIR / 'complexity_scalability.pdf'} and .png")


if __name__ == "__main__":
    main()
