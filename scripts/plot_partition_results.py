#!/usr/bin/env python3
"""Generate plots from aggregated partition results CSV."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]

ALGO_ORDER = ["HALO", "HALO_PART", "GROOT", "CLUB", "KAHYPAR", "PATOH"]


def clean_name(x):
    return str(x).replace("_reorder", "").upper()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "results" / "results_partition.csv"))
    ap.add_argument("--out-dir", default=str(ROOT / "plots" / "partition"))
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    df["algorithm"] = df["perm"].map(clean_name)
    order = [a for a in ALGO_ORDER if a in set(df["algorithm"])]
    for a in sorted(set(df["algorithm"])):
        if a not in order:
            order.append(a)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", font_scale=1.05)
    palette = sns.color_palette("Set2", n_colors=len(order))

    for metric in ["edge_cut_ratio", "imbalance"]:
        for k in sorted(df["k"].unique()):
            sub = df[df["k"] == k]
            if sub.empty:
                continue
            fig, ax = plt.subplots(figsize=(8, 4.5))
            sns.boxplot(data=sub, x="algorithm", y=metric, hue="algorithm", order=order, palette=palette, legend=False, ax=ax)
            ax.set_title(f"{metric.replace('_', ' ').title()} (k={k})")
            ax.set_xlabel("Algorithm")
            ax.set_ylabel(metric.replace("_", " ").title())
            ax.tick_params(axis="x", rotation=20)
            fig.tight_layout()
            for ext in ("png", "pdf"):
                fig.savefig(out / f"{metric}_k{k}.{ext}", dpi=300)
            plt.close(fig)
        # aggregate across k: mean per algo/k
        agg = df.groupby(["algorithm", "k"], as_index=False)[metric].mean()
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.lineplot(data=agg, x="k", y=metric, hue="algorithm", hue_order=order,
                     style="algorithm", markers=True, dashes=False, ax=ax)
        ax.set_title(f"Mean {metric.replace('_', ' ').title()} vs. k")
        ax.set_xlabel("k (number of blocks)")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_xscale("log", base=2)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{metric}_vs_k.{ext}", dpi=300)
        plt.close(fig)

    print(f"Plots written to {out}")


if __name__ == "__main__":
    main()
