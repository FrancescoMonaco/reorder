#!/usr/bin/env python3
"""Tufte-styled plots from aggregated partition results CSV (unified with plot_gnn_ogb.py)."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ALGO_ORDER = ["HALO", "HALO_PART", "GROOT", "CLUB", "KAHYPAR", "PATOH", "RABBIT", "RCM", "METIS"]

ALGO_STYLE = {
    "HALO":      {"color": "#1b4965", "marker": "o", "label": "HALO-Block"},
    "HALO_PART": {"color": "#2c6e91", "marker": "s", "label": "HALO-Part"},
    "GROOT":     {"color": "#d97706", "marker": "X", "label": "GROOT"},
    "CLUB":      {"color": "#5fa8d3", "marker": "*", "label": "CLUB"},
    "KAHYPAR":   {"color": "#b03a2e", "marker": "^", "label": "Mt-KaHyPar"},
    "PATOH":     {"color": "#7b6d8d", "marker": ">", "label": "PaToH"},
    "RABBIT":    {"color": "#0f766e", "marker": "P", "label": "Rabbit"},
    "RCM":       {"color": "#6b8e23", "marker": "D", "label": "RCM"},
    "METIS":     {"color": "#8c564b", "marker": "v", "label": "METIS"},
}
FALLBACK_COLORS = ["#3b5b70", "#64748b", "#9b2226", "#2a9d8f", "#6f3f35"]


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
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "axes.edgecolor": "#334155",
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


def clean_name(x: object) -> str:
    return str(x).replace("_reorder", "").upper()


def get_style(algo: str, idx: int) -> dict[str, str]:
    if algo in ALGO_STYLE:
        return ALGO_STYLE[algo]
    return {"color": FALLBACK_COLORS[idx % len(FALLBACK_COLORS)], "marker": "o", "label": algo}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "results" / "results_partition.csv"))
    ap.add_argument("--out-dir", default=str(ROOT / "plots" / "partition"))
    args = ap.parse_args()

    setup_tufte_rc()
    df = pd.read_csv(args.csv)
    df["algorithm"] = df["perm"].map(clean_name)
    order = [a for a in ALGO_ORDER if a in set(df["algorithm"])]
    for a in sorted(set(df["algorithm"])):
        if a not in order:
            order.append(a)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for metric in ["edge_cut_ratio", "imbalance"]:
        pretty_m = metric.replace("_", " ").title()
        for k in sorted(df["k"].unique()):
            sub = df[df["k"] == k]
            if sub.empty:
                continue
            fig, ax = plt.subplots(figsize=(7.6, 4.0))
            positions = np.arange(len(order))
            for i, algo in enumerate(order):
                vals = sub.loc[sub["algorithm"] == algo, metric].dropna().to_numpy()
                if vals.size == 0:
                    continue
                st = get_style(algo, i)
                q25, med, q75 = np.percentile(vals, [25, 50, 75])
                lo, hi = np.percentile(vals, [5, 95])
                # Tufte quartile-bar + bold median marker
                ax.plot([i, i], [lo, hi], color=st["color"], lw=1.1, alpha=0.55, zorder=2)
                ax.plot([i, i], [q25, q75], color=st["color"], lw=5.5, alpha=0.85, solid_capstyle="butt", zorder=3)
                ax.scatter([i], [med], color="white", edgecolors=st["color"], linewidths=2.0, s=55, zorder=4)
                ax.text(i + 0.14, med, f"{med:.3f}", fontsize=9.2, fontweight="bold",
                        color=st["color"], va="center", ha="left")

            ax.set_xticks(positions)
            ax.set_xticklabels([get_style(a, i)["label"] for i, a in enumerate(order)], rotation=18, ha="right")
            ax.set_ylabel(pretty_m)
            ax.set_title(f"{pretty_m} ($k={k}$)", loc="left", fontweight="bold")
            ax.yaxis.grid(True, linestyle=":", color="#e2e8f0", linewidth=0.7)
            ax.set_axisbelow(True)
            for ext in ("png", "pdf"):
                fig.savefig(out / f"{metric}_k{k}.{ext}", dpi=300)
            plt.close(fig)

        # Aggregate across k: mean per algo/k
        agg = df.groupby(["algorithm", "k"], as_index=False)[metric].mean()
        fig, ax = plt.subplots(figsize=(7.6, 4.0))
        for i, algo in enumerate(order):
            sub_a = agg[agg["algorithm"] == algo].sort_values("k")
            if sub_a.empty:
                continue
            st = get_style(algo, i)
            lw = 2.3 if "HALO" in algo else 1.7
            ax.plot(
                sub_a["k"], sub_a[metric],
                color=st["color"], marker=st["marker"], markersize=7.0,
                markeredgecolor="white", markeredgewidth=0.6, linewidth=lw,
                label=st["label"], zorder=4 if "HALO" in algo else 3,
            )
        ax.set_xscale("log", base=2)
        ax.set_xlabel(r"$k$ (number of blocks)")
        ax.set_ylabel(f"Mean {pretty_m}")
        ax.set_title(f"Mean {pretty_m} vs. $k$", loc="left", fontweight="bold")
        ax.yaxis.grid(True, linestyle=":", color="#e2e8f0", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=min(4, len(order)),
                  frameon=False, columnspacing=1.1, handletextpad=0.35)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{metric}_vs_k.{ext}", dpi=300)
        plt.close(fig)

    print(f"Plots written to {out}")


if __name__ == "__main__":
    main()
