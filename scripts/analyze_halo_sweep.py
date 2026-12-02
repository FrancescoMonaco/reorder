#!/usr/bin/env python3
"""HALO parameter-sweep analysis and visualization."""
import argparse, re
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd, seaborn as sns
ROOT = Path(__file__).resolve().parents[1]
ALGO_ORDER = ["HALO","HALO_PART","CLUB","GROOT","KAHYPAR","PATOH","TCA","SB_AMD","SB_RCM","SB_DEGREE","SB_GRAY","SB_RABBIT","SB_SLASHBURN"]

def clean_algo_name(x):
    if pd.isna(x): return "Unknown"
    x = str(x).replace("_reorder","").replace("_partition","").upper()
    m = re.match(r"^(HALO|CLUB|GROOT|KAHYPAR|PATOH|TCA|SB_[A-Z]+)", x)
    return m.group(1) if m else x

def load_and_prepare(csv_path):
    df = pd.read_csv(csv_path)
    df["algorithm"] = df["perm"].map(clean_algo_name)
    return df

def plot_block_density_violins(df, out_dir, b=8):
    col = "block_density_" + str(b)
    if col not in df.columns:
        print("  [skip] " + col); return
    sub = df.dropna(subset=[col,"algorithm"]).copy()
    if sub.empty:
        print("  [skip] no data " + col); return
    counts = sub["algorithm"].value_counts(); keep = counts[counts>=3].index
    sub = sub[sub["algorithm"].isin(keep)]
    order = [a for a in ALGO_ORDER if a in set(sub["algorithm"])]
    order += [a for a in sorted(sub["algorithm"].unique()) if a not in order]
    fig, ax = plt.subplots(figsize=(10,5))
    sns.violinplot(data=sub, x="algorithm", y=col, hue="algorithm", order=order, palette="Set2", cut=0, inner="box", linewidth=1, ax=ax, legend=False)
    ax.axhline(1.0, color="red", linestyle="--", alpha=0.5, label="Utopian (1.0)")
    ax.set_title("Block Density (b=" + str(b) + ") by Algorithm — Violin Plot")
    ax.set_xlabel("Algorithm"); ax.set_ylabel("Block Density b=" + str(b))
    ax.tick_params(axis="x", rotation=25); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / ("violin_block_density_b" + str(b) + ".png"), dpi=300)
    fig.savefig(out_dir / ("violin_block_density_b" + str(b) + ".pdf")); plt.close(fig)
    print("  [ok] violin_block_density_b" + str(b) + ".png")

def plot_paired_difference(df, out_dir, b=8, baseline="CLUB"):
    col = "block_density_" + str(b)
    if col not in df.columns: return
    sub = df.dropna(subset=[col,"algorithm","matrix"]).copy()
    if sub.empty: return
    halo = sub[sub["algorithm"]=="HALO"][["matrix",col]].rename(columns={col:"halo"})
    base = sub[sub["algorithm"]==baseline][["matrix",col]].rename(columns={col:baseline})
    merged = halo.merge(base, on="matrix", how="inner")
    if merged.empty:
        print("  [skip] no paired HALO-" + baseline); return
    merged["diff"] = merged["halo"]-merged[baseline]; merged = merged.sort_values("diff")
    fig, ax = plt.subplots(figsize=(9,5))
    colors = ["#d73027" if d<0 else "#1a9850" for d in merged["diff"]]
    ax.bar(range(len(merged)), merged["diff"], color=colors, alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Matrix (sorted by difference)")
    ax.set_ylabel("Δ Block Density b=" + str(b) + " (HALO − " + baseline + ")")
    ax.set_title("Paired Difference: HALO vs " + baseline + " (b=" + str(b) + ")")
    ax.tick_params(axis="x", labelsize=4)
    fig.tight_layout(); fig.savefig(out_dir / ("paired_diff_halo_vs_" + baseline + "_b" + str(b) + ".png"), dpi=300)
    fig.savefig(out_dir / ("paired_diff_halo_vs_" + baseline + "_b" + str(b) + ".pdf")); plt.close(fig)
    print("  [ok] paired_diff_halo_vs_" + baseline + "_b" + str(b) + ".png")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT/"results"/"results_analysis.csv"))
    ap.add_argument("--reordering", default=str(ROOT/"results"/"results_reordering.csv"))
    ap.add_argument("--partition", default=str(ROOT/"results"/"results_partition.csv"))
    ap.add_argument("--out-dir", default=str(ROOT/"plots"/"halo_analysis"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.0)
    df = load_and_prepare(Path(args.csv))
    print("  " + str(len(df)) + " rows, " + str(df["algorithm"].nunique()) + " algorithms")
    for b in (4,8,16): plot_block_density_violins(df, out_dir, b=b)
    plot_paired_difference(df, out_dir, b=8, baseline="CLUB")
    print("All plots written to " + str(out_dir))

if __name__ == "__main__": main()
