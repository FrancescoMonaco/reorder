#!/usr/bin/env python3
"""
Compare HALO achieved block density against the two theoretical packing bounds:
  1. Utopian block bound:      B_utopian = ceil(nnz(A) / (H * W))     -> delta_utopian ~ 1.0
  2. Column-tile packing bound: B_min(T_C) = sum_{e_t} ceil(|e_t| / H) -> delta_max(T_C) = nnz / (B_min * H * W)

Generates clean, Tufte-styled, publication-ready PDF and PNG figures plus an
aggregated CSV table (`results/density_bounds.csv`).

Data sources:
  - Default (`--source sbatchman`): joins `results/results_analysis.csv` with
    `SbatchMan/experiments/**/HALO_reorder/*/stdout.log` (all 389 SuiteSparse matrices).
  - Ablation CSV (`--from-csv results/halo_ablations_scrambled.csv`): reads
    directly from a `sweep4way` output CSV.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Tufte / publication muted palette (unified with plot_gnn_ogb.py)
C_HALO = "#1b4965"       # deep slate blue — HALO achieved density
C_CEIL = "#0f766e"       # muted teal — column-tile ceiling B_min(T_C)
C_UTOP = "#475569"       # neutral charcoal — utopian bound B_utopian
C_ORIG = "#64748b"       # cool slate grey — unreordered matrix
C_INFEAS = "#e2e8f0"     # ultra-light cool grey — infeasible region above delta_max
C_GAP = "#9db7c8"        # soft slate-blue — recoverable row-packing gap


def configure_tufte_rc() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "mathtext.fontset": "stix",
        "font.size": 11.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.titlepad": 10.0,
        "axes.labelsize": 11.5,
        "axes.labelcolor": "#1f2937",
        "axes.titlecolor": "#111111",
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10.0,
        "legend.frameon": False,
        "axes.linewidth": 0.9,
        "axes.edgecolor": "#334155",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "xtick.major.size": 4.2,
        "ytick.major.size": 4.2,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def style_axes(ax: plt.Axes, grid_axis: str | None = "y", offset_spines: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("bottom", "left"):
        if ax.spines[side].get_visible():
            ax.spines[side].set_color("#334155")
            ax.spines[side].set_linewidth(0.9)
            if offset_spines:
                ax.spines[side].set_position(("outward", 4))
    ax.set_axisbelow(True)
    ax.grid(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color="#e2e8f0", linewidth=0.65, alpha=0.8, linestyle=":")


def geomean(vals: list[float] | np.ndarray) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[arr > 0]
    if arr.size == 0:
        return 0.0
    return float(np.exp(np.mean(np.log(arr))))


def load_from_sbatchman(
    analysis_csv: Path,
    exp_root: Path,
    b: int = 8,
) -> list[dict]:
    """Join HALO_reorder SbatchMan stdout logs (exact B_min) with results_analysis.csv."""
    pat_halo = re.compile(
        r"\[halo\].*ntiles=(\d+)\s+min_blocks=(\d+)\s+psi=([\d.]+)\s+delta_hw=([\d.]+)"
    )
    pat_mtx = re.compile(r"Loading matrix:\s+(\S+)")

    halo_logs: dict[str, dict] = {}
    for p in sorted(exp_root.rglob("HALO_reorder/*/stdout.log")):
        txt = p.read_text(errors="ignore")
        mh = pat_halo.search(txt)
        mm = pat_mtx.search(txt)
        if mh and mm:
            mname = Path(mm.group(1)).name
            # Later timestamp directories overwrite earlier ones (sorted path order)
            halo_logs[mname] = {
                "ntiles": int(mh.group(1)),
                "min_tile_blocks": int(mh.group(2)),
                "psi_log": float(mh.group(3)),
                "delta_hw_log": float(mh.group(4)),
            }

    orig_map: dict[str, dict] = {}
    halo_an: dict[str, dict] = {}
    bd_col = f"block_density_{b}"
    nb_col = f"nonzero_blocks_{b}"

    with analysis_csv.open() as f:
        for r in csv.DictReader(f):
            if not r.get(bd_col):
                continue
            if r["perm"] == "None":
                orig_map[r["matrix"]] = r
            elif r["perm"] == "HALO_reorder":
                halo_an[r["matrix"]] = r

    records: list[dict] = []
    b2 = b * b
    for mname, hl in sorted(halo_logs.items()):
        if mname not in halo_an:
            continue
        ha = halo_an[mname]
        rows = int(float(ha["rows"]))
        cols = int(float(ha["cols"]))
        nnz = int(float(ha["nnz"]))
        if rows <= 0 or nnz <= 0:
            continue
        b_utop = (nnz + b2 - 1) // b2
        b_min = hl["min_tile_blocks"]
        nt = hl["ntiles"]
        d_hw = nnz / (nt * b2)
        d_max = nnz / (b_min * b2)
        d_utop = min(1.0, nnz / (b_utop * b2))
        d_orig = float(orig_map[mname][bd_col]) if mname in orig_map else math.nan
        nt_orig = int(float(orig_map[mname][nb_col])) if (mname in orig_map and orig_map[mname].get(nb_col)) else -1

        records.append({
            "matrix": mname.removesuffix(".mtx"),
            "rows": rows,
            "cols": cols,
            "nnz": nnz,
            "mean_deg": nnz / rows,
            "b": b,
            "ntiles": nt,
            "min_tile_blocks": b_min,
            "utopian_blocks": b_utop,
            "ntiles_orig": nt_orig,
            "delta_orig": d_orig,
            "delta_hw": d_hw,
            "delta_max": d_max,
            "delta_utopian": d_utop,
            "psi": nt / b_min,
            "ratio_utopian": nt / b_utop,
            "ceiling_gap_ratio": b_min / b_utop,
            "ceiling_efficiency": d_hw / d_max,  # = 1 / psi in (0, 1]
        })
    return records


def load_from_ablation_csv(csv_path: Path, ablation_name: str) -> list[dict]:
    records: list[dict] = []
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            if r.get("ablation") != ablation_name:
                continue
            rows = int(r["rows"])
            cols = int(r["cols"])
            nnz = int(r["nnz"])
            b = int(r["b"])
            b2 = b * b
            nt = int(r["ntiles"])
            b_min = int(r["min_tile_blocks"])
            b_utop = int(r["utopian_blocks"])
            d_hw = float(r["delta_hw"])
            d_max = float(r["delta_max"])
            d_utop = min(1.0, nnz / (b_utop * b2))
            records.append({
                "matrix": r["matrix"],
                "rows": rows,
                "cols": cols,
                "nnz": nnz,
                "mean_deg": float(r["mean_deg"]),
                "b": b,
                "ntiles": nt,
                "min_tile_blocks": b_min,
                "utopian_blocks": b_utop,
                "ntiles_orig": -1,
                "delta_orig": math.nan,
                "delta_hw": d_hw,
                "delta_max": d_max,
                "delta_utopian": d_utop,
                "psi": nt / b_min,
                "ratio_utopian": nt / b_utop,
                "ceiling_gap_ratio": b_min / b_utop,
                "ceiling_efficiency": d_hw / d_max,
            })
    return records


def write_summary_csv(records: list[dict], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "matrix", "rows", "cols", "nnz", "mean_deg", "b",
        "ntiles", "min_tile_blocks", "utopian_blocks", "ntiles_orig",
        "delta_orig", "delta_hw", "delta_max", "delta_utopian",
        "psi", "ratio_utopian", "ceiling_gap_ratio", "ceiling_efficiency",
    ]
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for rec in sorted(records, key=lambda x: x["delta_max"]):
            w.writerow(rec)


def rolling_median(y: np.ndarray, win: int) -> np.ndarray:
    n = len(y)
    if n <= 3:
        return y.copy()
    win = max(3, min(win, n))
    half = win // 2
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = np.nanmedian(y[lo:hi])
    return out


def plot_density_bounds_overview(
    records: list[dict],
    out_dir: Path,
    b: int = 8,
    show_orig: bool = True,
) -> None:
    """Two-panel Tufte overview:
    (a) Rank-ordered density profile across all matrices vs. B_min(T_C) and B_utopian.
    (b) Degree-stratified Cleveland dumbbell comparing Orig -> HALO -> B_min(T_C) -> Utopian.
    """
    n = len(records)
    recs_sorted = sorted(records, key=lambda x: (x["delta_max"], x["delta_hw"]))
    pct = np.linspace(0.0, 100.0, n)
    d_max = np.array([r["delta_max"] for r in recs_sorted])
    d_hw = np.array([r["delta_hw"] for r in recs_sorted])
    d_orig = np.array([r["delta_orig"] for r in recs_sorted])
    has_orig = show_orig and np.isfinite(d_orig).sum() >= max(3, n // 2)

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(10.4, 3.85),
        gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.30},
    )

    # =========================================================================
    # Panel (a): Rank-Ordered Density Ceiling vs. Achieved Density
    # =========================================================================
    style_axes(ax1, grid_axis="y", offset_spines=True)

    # Soft region above delta_max: structurally infeasible for ANY row permutation
    ax1.fill_between(pct, d_max, 1.0, color=C_INFEAS, alpha=0.45, linewidth=0, zorder=1)
    # Soft region between HALO trend and delta_max: remaining row-packing gap
    win = max(9, (n // 18) | 1)
    d_hw_med = rolling_median(d_hw, win)
    ax1.fill_between(pct, d_hw_med, d_max, color=C_GAP, alpha=0.22, linewidth=0, zorder=2)

    # Utopian bound (delta = 1.0)
    ax1.axhline(1.0, color=C_UTOP, linestyle=(0, (4, 3)), linewidth=1.0, zorder=3)

    # Column-tile ceiling curve delta_max(T_C)
    ax1.plot(pct, d_max, color=C_CEIL, linewidth=1.9, zorder=5)

    # Individual HALO achieved densities (subtle jitter-free micro-dots) + rolling median
    ax1.scatter(pct, d_hw, s=8 if n > 60 else 24, color=C_HALO, alpha=0.28 if n > 60 else 0.75,
                edgecolors="none", zorder=4, rasterized=(n > 100))
    if n > 25:
        ax1.plot(pct, d_hw_med, color=C_HALO, linewidth=2.0, zorder=6)

    # Unreordered rolling median (subtle reference)
    if has_orig:
        d_orig_med = rolling_median(d_orig, win)
        ax1.plot(pct, d_orig_med, color=C_ORIG, linewidth=1.2, linestyle=":", zorder=4)

    # Direct Tufte annotations (no boxed legend)
    ax1.text(2.0, 1.018, r"Utopian bound $B_{\mathrm{utopian}}$ ($\delta = 1.0$)",
             color="#444444", fontsize=8.8, va="bottom", ha="left")
    ax1.text(24.0, 0.70, "Infeasible for any\nrow permutation",
             color="#5f6b75", fontsize=8.6, style="italic", ha="center", va="center")

    # Direct curve labels placed near clean right-side coordinates
    idx_lbl_c = int(0.84 * (n - 1))
    ax1.annotate(
        r"Column-tile ceiling $\delta_{\max}(\mathcal{T}_C)$",
        xy=(pct[idx_lbl_c], d_max[idx_lbl_c]),
        xytext=(50.0, 0.56),
        color=C_CEIL,
        fontsize=8.8,
        fontweight="medium",
        ha="center",
        arrowprops=dict(arrowstyle="-", color=C_CEIL, lw=0.75, shrinkA=2, shrinkB=3),
    )

    idx_lbl_h = int(0.89 * (n - 1))
    ax1.annotate(
        r"HALO achieved $\delta_{" + f"{b}\\times {b}" + r"}$" + ("\n(points + median)" if n > 25 else ""),
        xy=(pct[idx_lbl_h], d_hw_med[idx_lbl_h]),
        xytext=(99.5, 0.018),
        color=C_HALO,
        fontsize=8.3,
        fontweight="medium",
        ha="right",
        va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=1.0),
        arrowprops=dict(arrowstyle="-", color=C_HALO, lw=0.75, shrinkA=2, shrinkB=3),
    )

    if has_orig:
        idx_lbl_o = int(0.24 * (n - 1))
        ax1.annotate(
            "Unreordered (median)",
            xy=(pct[idx_lbl_o], d_orig_med[idx_lbl_o]),
            xytext=(15.0, 0.255),
            color="#6e6e6e",
            fontsize=8.0,
            ha="left",
            va="bottom",
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.65, linestyle=":", shrinkA=2, shrinkB=3),
        )

    # Subtle median marker
    med_c = float(np.median(d_max))
    med_h = float(np.median(d_hw))
    ax1.axvline(50.0, ymin=0.0, ymax=med_c / 1.06, color="#bbbbbb", linewidth=0.6, linestyle="--", zorder=2)

    ax1.set_xlim(-1.5, 101.5)
    ax1.set_ylim(0.0, 1.06)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_xlabel(f"Matrix percentile rank sorted by ceiling ($N = {n}$)")
    ax1.set_ylabel(rf"Block fill density $\delta_{{{b}\times {b}}}$")
    ax1.set_title(r"(a) Achieved Density vs. Feasible & Utopian Ceilings", loc="left", fontsize=12.0, fontweight="bold")

    # =========================================================================
    # Panel (b): Degree-Stratified Tufte Dumbbell (Orig -> HALO -> Ceiling)
    # =========================================================================
    style_axes(ax2, grid_axis="x", offset_spines=True)
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="y", length=0)

    strata_defs = [
        (0.0, 8.0, r"$\bar{d} < 8$"),
        (8.0, 32.0, r"$8 \leq \bar{d} < 32$"),
        (32.0, 128.0, r"$32 \leq \bar{d} < 128$"),
        (128.0, float("inf"), r"$\bar{d} \geq 128$"),
    ]
    strata = []
    for lo, hi, lbl in strata_defs:
        sub = [r for r in records if lo <= r["mean_deg"] < hi]
        if sub:
            strata.append((lbl, sub))
    # Overall row at bottom (separated by subtle divider)
    strata.append(("All matrices", records))

    y_pos = np.arange(len(strata))[::-1].astype(float)
    # Slight extra visual gap before "All matrices"
    if len(strata) > 1:
        y_pos[-1] -= 0.35

    ax2.axvline(1.0, color=C_UTOP, linestyle=(0, (4, 3)), linewidth=1.0, zorder=1)
    ax2.text(0.985, y_pos[0] + 0.44, r"$B_{\mathrm{utopian}}$", color="#555555",
             fontsize=8.3, ha="right", va="bottom")

    for idx, (lbl, sub) in enumerate(strata):
        y = y_pos[idx]
        is_all = (lbl == "All matrices")
        gm_h = geomean([r["delta_hw"] for r in sub])
        gm_c = geomean([r["delta_max"] for r in sub])
        gm_psi = gm_c / gm_h if gm_h > 0 else 0.0
        eff_pct = (gm_h / gm_c * 100.0) if gm_c > 0 else 0.0
        orig_vals = [r["delta_orig"] for r in sub if math.isfinite(r["delta_orig"]) and r["delta_orig"] > 0]
        gm_o = geomean(orig_vals) if orig_vals else math.nan

        # HALO IQR whisker (very thin, unobtrusive)
        q25, q75 = np.percentile([r["delta_hw"] for r in sub], [25, 75])
        ax2.plot([q25, q75], [y - 0.14, y - 0.14], color=C_HALO, alpha=0.35, lw=1.2, zorder=2)

        # Orig -> HALO gain segment
        if math.isfinite(gm_o):
            ax2.plot([gm_o, gm_h], [y, y], color=C_HALO, lw=1.8 if is_all else 1.4, zorder=3)
            ax2.scatter([gm_o], [y], s=32 if is_all else 26, facecolor="white",
                        edgecolor=C_ORIG, linewidth=1.1, zorder=4)

        # HALO -> Ceiling remaining packing gap (dotted)
        ax2.plot([gm_h, gm_c], [y, y], color=C_CEIL, lw=1.3, linestyle=(0, (2, 2)), zorder=3)

        # HALO marker & Ceiling marker
        ax2.scatter([gm_h], [y], s=48 if is_all else 38, color=C_HALO, zorder=5)
        ax2.scatter([gm_c], [y], s=44 if is_all else 34, color=C_CEIL, marker="D", zorder=5)

        # Direct concise annotation to the right of ceiling marker
        ax2.text(
            gm_c + 0.028, y,
            rf"{eff_pct:.0f}% of ceil. ($\Psi\!=\!{gm_psi:.2f}$)",
            color="#222222" if is_all else "#333333",
            fontsize=8.3,
            fontweight="semibold" if is_all else "normal",
            va="center",
            ha="left",
        )

    # Subtle separator above "All matrices"
    if len(strata) > 1:
        sep_y = (y_pos[-2] + y_pos[-1]) / 2.0
        ax2.axhline(sep_y, color="#dddddd", linewidth=0.7, zorder=1)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"{lbl}\n($n={len(sub)}$)" for lbl, sub in strata], fontsize=8.8)
    ax2.set_xlim(0.0, 1.04)
    ax2.set_ylim(y_pos[-1] - 0.65, y_pos[0] + 0.72)
    ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_xlabel(rf"Geometric mean density $\delta_{{{b}\times {b}}}$ (IQR bars)")
    ax2.set_title(r"(b) Density Recovery by Mean Degree $\bar{d}$", loc="left", fontsize=12.0, fontweight="bold")

    # Minimal inline symbol key at top of panel (b)
    key_y = y_pos[0] + 0.47
    key_items = []
    if has_orig:
        key_items.append(("o", "white", C_ORIG, "Orig"))
    key_items.append(("o", C_HALO, C_HALO, "HALO"))
    key_items.append(("D", C_CEIL, C_CEIL, r"$\delta_{\max}(\mathcal{T}_C)$"))
    x_cur = 0.02
    for mk, fc, ec, text in key_items:
        ax2.scatter([x_cur], [key_y], s=24, marker=mk, facecolor=fc, edgecolor=ec, lw=1.0, zorder=6)
        ax2.text(x_cur + 0.032, key_y, text, fontsize=8.2, color="#333333", va="center", ha="left")
        x_cur += 0.23 if mk == "o" else 0.30

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_path = out_dir / f"density_vs_bounds_b{b}.{ext}"
        fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_block_count_parity(records: list[dict], out_dir: Path, b: int = 8) -> None:
    """Single-panel log-log Tufte parity plot directly matching the block-count
    definition: achieved non-zero blocks B_HALO vs. B_min(T_C) and B_utopian.
    """
    b_utop = np.array([r["utopian_blocks"] for r in records], dtype=np.float64)
    b_min = np.array([r["min_tile_blocks"] for r in records], dtype=np.float64)
    nt = np.array([r["ntiles"] for r in records], dtype=np.float64)
    deg = np.array([r["mean_deg"] for r in records], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    style_axes(ax, grid_axis=None, offset_spines=True)

    lo = min(b_utop.min(), b_min.min()) * 0.6
    hi = max(nt.max(), b_min.max()) * 1.6
    xs = np.logspace(np.log10(lo), np.log10(hi), 200)

    # Subtle diagonal ratio guides (1x, 2x, 5x, 20x) with non-overlapping direct labels
    log_lo, log_hi = np.log10(lo), np.log10(hi)
    span = log_hi - log_lo
    for mult, ls, col, lbl, frac, va, y_nudge in [
        (1.0, "-", "#333333", "1× (bound)", 0.78, "top", 0.78),
        (2.0, "--", "#888888", "2×", 0.86, "bottom", 1.08),
        (5.0, ":", "#aaaaaa", "5×", 0.84, "bottom", 1.08),
        (20.0, ":", "#bbbbbb", "20×", 0.82, "bottom", 1.08),
    ]:
        ax.plot(xs, mult * xs, linestyle=ls, color=col, linewidth=0.9 if mult == 1 else 0.7, zorder=1)
        y_pos = 10 ** (log_lo + frac * span)
        x_pos = y_pos / mult
        if lo * 1.4 <= x_pos <= hi * 0.78 and lo * 1.4 <= y_pos <= hi * 0.85:
            ax.text(x_pos, y_pos * y_nudge, lbl, fontsize=8.2, color=col,
                    va=va, ha="center", rotation=38)

    # Points vs. B_utopian (light muted grey)
    ax.scatter(b_utop, nt, s=11, color="#b5b5b5", alpha=0.42, edgecolors="none",
               zorder=2, rasterized=(len(records) > 100))

    # Points vs. B_min(T_C): distinguish low-deg (<32) and high-deg (>=32) subtly
    low_m = deg < 32.0
    hi_m = ~low_m
    ax.scatter(b_min[low_m], nt[low_m], s=12, color=C_HALO, alpha=0.38,
               edgecolors="none", zorder=3, rasterized=(len(records) > 100))
    ax.scatter(b_min[hi_m], nt[hi_m], s=18, color=C_CEIL, alpha=0.78,
               edgecolors="white", linewidth=0.25, zorder=4)

    med_u = float(np.median(nt / b_utop))
    med_c = float(np.median(nt / b_min))
    med_c_hi = float(np.median(nt[hi_m] / b_min[hi_m])) if hi_m.any() else math.nan

    # Direct uncluttered legend in bottom-right whitespace
    ax.scatter([], [], s=18, color="#b5b5b5", label=rf"vs. $B_{{\mathrm{{utopian}}}}$ (med. {med_u:.1f}×)")
    ax.scatter([], [], s=18, color=C_HALO, alpha=0.7, label=rf"vs. $B_{{\min}}(\mathcal{{T}}_C)$, $\bar{{d}}<32$ (all med. $\Psi={med_c:.2f}$×)")
    if hi_m.any():
        ax.scatter([], [], s=22, color=C_CEIL, label=rf"vs. $B_{{\min}}(\mathcal{{T}}_C)$, $\bar{{d}}\geq 32$ (med. $\Psi={med_c_hi:.2f}$×)")
    ax.legend(loc="lower right", handletextpad=0.35, borderaxespad=0.6, fontsize=10.0)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(rf"Lower bound block count ($B_{{\mathrm{{utopian}}}}$ or $B_{{\min}}(\mathcal{{T}}_C)$, $H\!=\!W\!=\!{b}$)")
    ax.set_ylabel(rf"HALO non-zero blocks $\mathrm{{nnzb}}_{{{b}\times {b}}}$")
    ax.set_title(rf"Achieved Blocks vs. Packing Lower Bounds ($N={len(records)}$)", loc="left", fontsize=12.0, fontweight="bold", pad=11)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_path = out_dir / f"blocks_vs_bounds_parity_b{b}.{ext}"
        fig.savefig(out_path, dpi=300)
    plt.close(fig)


ALGO_DISPLAY = {
    "HALO_reorder": "HALO",
    "CLUB_reorder": "CLUB",
    "SB_rcm": "RCM",
    "SB_amd": "AMD",
    "KAHYPAR_reorder": "Mt-KaHyPar",
    "SB_metis": "METIS",
    "SB_patoh": "PaToH",
    "None": "Original",
    "SB_rabbit": "Rabbit",
    "SB_degree": "Degree",
    "SB_gray": "Gray",
    "random1D": "Random",
}

DEFAULT_RANK_ALGOS = [
    "HALO_reorder",
    "CLUB_reorder",
    "SB_rcm",
    "SB_amd",
    "KAHYPAR_reorder",
    "SB_patoh",
    "None",
    "SB_rabbit",
    "SB_gray",
    "random1D",
]

PROFILE_CURVE_STYLES = [
    ("HALO_reorder", "HALO", C_HALO, "-", 2.1, 6),
    ("SB_rcm", "RCM", "#c27d2e", "--", 1.45, 5),
    ("SB_patoh", "PaToH", "#7d4e7d", "-.", 1.35, 4),
    ("KAHYPAR_reorder", "Mt-KaHyPar", "#b84a45", (0, (2, 1.5)), 1.35, 4),
    ("random1D", "Random", "#a0a0a0", ":", 1.1, 3),
]


def load_algorithm_densities(
    analysis_csv: Path,
    records: list[dict],
    b: int = 8,
) -> dict[str, dict[str, float]]:
    """Load block_density_<b> for every algorithm on the matrices present in `records`."""
    valid_mats = {r["matrix"] + ".mtx" for r in records}
    bd_col = f"block_density_{b}"
    out: dict[str, dict[str, float]] = {}
    with analysis_csv.open() as f:
        for row in csv.DictReader(f):
            m = row.get("matrix", "")
            val = row.get(bd_col, "")
            if m not in valid_mats or not val:
                continue
            v = float(val)
            if v <= 0.0:
                continue
            out.setdefault(row["perm"], {})[m.removesuffix(".mtx")] = v
    return out


def plot_algorithm_comparison(
    records: list[dict],
    algo_dens: dict[str, dict[str, float]],
    out_dir: Path,
    b: int = 8,
    algos: list[str] | None = None,
) -> None:
    """Two-panel Tufte comparison of HALO and competing reordering algorithms
    against both B_min(T_C) (column-tile ceiling) and B_utopian (delta = 1.0)
    on the exact common intersection of matrices.
    """
    rank_algos = [a for a in (algos or DEFAULT_RANK_ALGOS) if a in algo_dens]
    if "HALO_reorder" not in rank_algos or len(rank_algos) < 2:
        return

    rec_by_m = {r["matrix"]: r for r in records}
    common_set = set(rec_by_m.keys())
    for a in rank_algos:
        common_set &= set(algo_dens[a].keys())
    if len(common_set) < 5:
        return

    common_recs = sorted(
        (rec_by_m[m] for m in common_set),
        key=lambda x: (x["delta_max"], x["delta_hw"]),
    )
    n = len(common_recs)
    mats = [r["matrix"] for r in common_recs]
    d_max_arr = np.array([r["delta_max"] for r in common_recs], dtype=np.float64)
    gm_ceil = geomean(d_max_arr)

    # Sort algorithms by geometric mean density (highest at top)
    algo_stats = []
    for a in rank_algos:
        vals = np.array([algo_dens[a][m] for m in mats], dtype=np.float64)
        gm_v = geomean(vals)
        q25, q75 = np.percentile(vals, [25, 75])
        eff_pct = (gm_v / gm_ceil) * 100.0 if gm_ceil > 0 else 0.0
        algo_stats.append((a, ALGO_DISPLAY.get(a, a), gm_v, q25, q75, eff_pct, vals))
    algo_stats.sort(key=lambda x: x[2], reverse=True)

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(10.6, 4.15),
        gridspec_kw={"width_ratios": [1.08, 1.18], "wspace": 0.28},
    )

    # =========================================================================
    # Panel (a): Horizontal Log-Scale Tufte Dot-Whisker Ranking vs. Bounds
    # =========================================================================
    style_axes(ax1, grid_axis="x", offset_spines=True)
    ax1.spines["left"].set_visible(False)
    ax1.tick_params(axis="y", length=0)

    n_a = len(algo_stats)
    y_pos = np.arange(n_a)[::-1].astype(float)

    # Shaded infeasible region between geomean delta_max(T_C) and Utopian (1.0)
    ax1.axvspan(gm_ceil, 1.0, color=C_INFEAS, alpha=0.42, zorder=0)
    ax1.axvline(gm_ceil, color=C_CEIL, linewidth=1.6, zorder=2)
    ax1.axvline(1.0, color=C_UTOP, linestyle=(0, (4, 3)), linewidth=1.0, zorder=2)

    # Top labels for the two vertical bound lines
    ax1.text(gm_ceil * 0.94, y_pos[0] + 0.56, r"$\delta_{\max}(\mathcal{T}_C)$" + f"\n({gm_ceil:.2f})",
             color=C_CEIL, fontsize=8.2, ha="right", va="bottom", fontweight="medium")
    ax1.text(0.95, y_pos[0] + 0.56, r"$B_{\mathrm{utopian}}$" + "\n(1.00)",
             color="#444444", fontsize=8.2, ha="right", va="bottom")
    ax1.text(math.sqrt(gm_ceil * 1.0), y_pos[-1] + 0.65, "Infeasible\n(row-perm.)",
             color="#5f6b75", fontsize=7.9, style="italic", ha="center", va="center")

    for i, (key, label, gm_v, q25, q75, eff_pct, _vals) in enumerate(algo_stats):
        y = y_pos[i]
        is_halo = (key == "HALO_reorder")
        is_orig = (key == "None")
        is_rand = (key == "random1D")

        col = C_HALO if is_halo else ("#888888" if (is_orig or is_rand) else "#4b5a68")
        # Subtle IQR range bar
        ax1.plot([q25, q75], [y, y], color=col, alpha=0.45 if is_halo else 0.28,
                 lw=2.2 if is_halo else 1.4, solid_capstyle="round", zorder=3)
        # Geomean dot
        ax1.scatter(
            [gm_v], [y],
            s=54 if is_halo else 34,
            facecolor="white" if is_orig else col,
            edgecolor=col,
            linewidth=1.2 if is_orig else 0.6,
            zorder=5 if is_halo else 4,
        )
        # Direct concise numeric value without crossing the vertical delta_max line
        right_edge = max(q75, gm_v)
        if right_edge * 2.55 > gm_ceil:
            txt_x = gm_ceil * 1.10
        else:
            txt_x = right_edge * 1.12
        ax1.text(
            txt_x, y,
            f"{gm_v:.3f} ({eff_pct:.0f}%)",
            color=C_HALO if is_halo else "#333333",
            fontsize=8.1,
            fontweight="semibold" if is_halo else "normal",
            va="center",
            ha="left",
            zorder=6,
        )

    ax1.set_xscale("log")
    ax1.set_xlim(0.011, 1.15)
    ax1.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5, 1.0])
    ax1.set_xticklabels(["0.02", "0.05", "0.10", "0.20", "0.50", "1.0"])
    ax1.xaxis.set_minor_locator(mticker.NullLocator())
    ax1.set_yticks(y_pos)
    ytick_labels = ax1.set_yticklabels([x[1] for x in algo_stats], fontsize=9.0)
    for lbl_obj, stat in zip(ytick_labels, algo_stats):
        if stat[0] == "HALO_reorder":
            lbl_obj.set_fontweight("semibold")
            lbl_obj.set_color(C_HALO)
    ax1.set_ylim(y_pos[-1] - 0.65, y_pos[0] + 1.35)
    ax1.set_xlabel(rf"Geometric mean density $\delta_{{{b}\times {b}}}$ (log scale, bars: IQR)")
    ax1.set_title(rf"(a) Algorithm Density vs. Bounds ($N={n}$ common)", loc="left", fontsize=12.0, fontweight="bold")

    # =========================================================================
    # Panel (b): Rank-Ordered Rolling Median Profile (HALO vs. Key Baselines)
    # =========================================================================
    style_axes(ax2, grid_axis="y", offset_spines=True)

    pct = np.linspace(0.0, 100.0, n)
    win = max(11, (n // 16) | 1)

    ax2.fill_between(pct, d_max_arr, 1.0, color=C_INFEAS, alpha=0.45, linewidth=0, zorder=1)
    ax2.axhline(1.0, color=C_UTOP, linestyle=(0, (4, 3)), linewidth=1.0, zorder=2)
    ax2.plot(pct, d_max_arr, color=C_CEIL, linewidth=1.9, zorder=5,
             label=r"Ceiling $\delta_{\max}(\mathcal{T}_C)$")

    for key, label, col, ls, lw, zo in PROFILE_CURVE_STYLES:
        if key not in algo_dens:
            continue
        arr = np.array([algo_dens[key][m] for m in mats], dtype=np.float64)
        med_curve = rolling_median(arr, win)
        ax2.plot(pct, med_curve, color=col, linestyle=ls, linewidth=lw, zorder=zo, label=label)

    ax2.text(98.5, 1.018, r"Utopian $B_{\mathrm{utopian}}$ ($\delta=1.0$)",
             color="#444444", fontsize=8.4, va="bottom", ha="right")

    # Clean frameless legend tucked neatly in the empty upper-left infeasible region
    ax2.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.94),
        ncol=2,
        columnspacing=1.1,
        handlelength=2.0,
        handletextpad=0.5,
        fontsize=8.4,
        frameon=False,
    )

    ax2.set_xlim(-1.5, 101.5)
    ax2.set_ylim(0.0, 1.06)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_xlabel(rf"Matrix percentile rank sorted by ceiling ($N={n}$)")
    ax2.set_ylabel(rf"Rolling-median density $\delta_{{{b}\times {b}}}$")
    ax2.set_title("(b) Density Profile: HALO vs. Key Baselines", loc="left", fontsize=12.0, fontweight="bold")

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_path = out_dir / f"density_bounds_algorithms_b{b}.{ext}"
        fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Plot HALO achieved density vs. B_utopian and B_min(T_C) bounds (Tufte style)."
    )
    ap.add_argument(
        "--from-csv",
        type=Path,
        default=None,
        help="Optional sweep4way CSV (e.g. results/halo_ablations_scrambled.csv). "
             "When omitted, aggregates all HALO_reorder runs from SbatchMan + results_analysis.csv.",
    )
    ap.add_argument(
        "--ablation",
        type=str,
        default="A1_BottomK_Fractional_Jaccard",
        help="Ablation row name to plot when using --from-csv.",
    )
    ap.add_argument(
        "--analysis-csv",
        type=Path,
        default=ROOT / "results" / "results_analysis.csv",
        help="Path to results_analysis.csv (used in default SbatchMan mode).",
    )
    ap.add_argument(
        "--exp-root",
        type=Path,
        default=ROOT / "SbatchMan" / "experiments",
        help="Path to SbatchMan experiments directory.",
    )
    ap.add_argument("--b", type=int, default=8, help="Hardware block size H=W (default: 8).")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "plots" / "density_bounds",
        help="Directory to write PDF/PNG figures.",
    )
    ap.add_argument(
        "--out-csv",
        type=Path,
        default=ROOT / "results" / "density_bounds.csv",
        help="Path to write aggregated CSV with both bounds and achieved metrics.",
    )
    ap.add_argument(
        "--no-orig",
        action="store_true",
        help="Omit unreordered baseline from Panel (a) and Panel (b).",
    )
    args = ap.parse_args()

    if args.from_csv is not None:
        records = load_from_ablation_csv(args.from_csv, args.ablation)
        b = records[0]["b"] if records else args.b
    else:
        records = load_from_sbatchman(args.analysis_csv, args.exp_root, b=args.b)
        b = args.b

    if not records:
        raise SystemExit("Error: no matching matrix records found.")

    write_summary_csv(records, args.out_csv)

    configure_tufte_rc()
    plot_density_bounds_overview(records, args.out_dir, b=b, show_orig=not args.no_orig)
    plot_block_count_parity(records, args.out_dir, b=b)

    algo_figs = []
    if args.from_csv is None and args.analysis_csv.exists():
        algo_dens = load_algorithm_densities(args.analysis_csv, records, b=b)
        plot_algorithm_comparison(records, algo_dens, args.out_dir, b=b)
        algo_figs = [f"density_bounds_algorithms_b{b}.pdf", f"density_bounds_algorithms_b{b}.png"]

    # Concise console summary
    d_hw = np.array([r["delta_hw"] for r in records])
    d_max = np.array([r["delta_max"] for r in records])
    psi = np.array([r["psi"] for r in records])
    u_gap = np.array([r["ceiling_gap_ratio"] for r in records])
    eff = d_hw / d_max

    print(f"Processed {len(records)} matrices (b={b}) -> {args.out_csv}")
    print(f"  Median delta_hw           : {np.median(d_hw):.4f}  (geomean {geomean(d_hw):.4f})")
    print(f"  Median delta_max(T_C)     : {np.median(d_max):.4f}  (geomean {geomean(d_max):.4f})")
    print(f"  Median eff (delta/d_max)  : {np.median(eff)*100:.1f}%   (geomean {geomean(eff)*100:.1f}%)")
    print(f"  Median Psi = B / B_min    : {np.median(psi):.3f}x  (geomean {geomean(psi):.3f}x)")
    print(f"  Median B_min / B_utopian  : {np.median(u_gap):.3f}x  (geomean {geomean(u_gap):.3f}x)")
    print(f"Figures written to {args.out_dir}:")
    for name in (f"density_vs_bounds_b{b}.pdf", f"density_vs_bounds_b{b}.png",
                 f"blocks_vs_bounds_parity_b{b}.pdf", f"blocks_vs_bounds_parity_b{b}.png",
                 *algo_figs):
        print(f"  {args.out_dir / name}")


if __name__ == "__main__":
    main()
