#!/usr/bin/env python3
"""
Tufte-Styled Publication Figures for Extreme-k & Strong-Scaling Experiments
===========================================================================
Reads one or more CSV files produced by `scripts/run_extreme_k.py` and
generates clean, uncluttered, serif Tufte-styled PDF (vector) and 300-DPI PNG
figures in `plots/extreme_k/`:

  1. extreme_k_breakdown.{pdf,png}
       2-row small multiples across matrices:
         Row 1: Pure in-memory time (s, log scale) vs. k, with flat horizontal
                bands for HALO-Block (k-independent) and explicit TLE/OOM
                failure markers at the timeout ceiling.
         Row 2: Achieved 8x8 block density delta_{8x8} vs. k, with Original
                baseline and HALO-Block reference line.
  2. extreme_k_memory_pareto.{pdf,png}
       Two-panel figure:
         Left:  Peak RSS (MB, log scale) vs. k (showing multilevel memory
                growth vs. flat O(N + nnz) HALO footprint).
         Right: Quality-Runtime Pareto frontier (reorder time vs. delta_{8x8}
                at best feasible k per matrix/tool).
  3. strong_scaling_throughput.{pdf,png}
       Two-panel figure (when strong_scaling rows are present):
         Left:  Throughput (Mnnz/s) vs. OpenMP/TBB threads T.
         Right: HALO-Block per-phase latency breakdown (Sketch / Wavefront /
                Packing) across thread counts.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Muted publication Tufte palette (consistent with plot_density_bounds.py)
PALETTE = {
    "HALO-Block":       "#1f4e79",  # deep slate blue
    "HALO-Part":        "#2e7d5b",  # muted forest teal
    "Mt-KaHyPar-HG":    "#b85c2e",  # burnt terracotta
    "Mt-KaHyPar-Graph": "#d48c46",  # warm ochre
    "PaToH-Speed":      "#7a4b8a",  # muted plum
    "PaToH-Quality":    "#9c2f4f",  # deep burgundy
    "Original":         "#7f7f7f",  # neutral grey
}

MARKERS = {
    "HALO-Block":       "o",
    "HALO-Part":        "s",
    "Mt-KaHyPar-HG":    "^",
    "Mt-KaHyPar-Graph": "v",
    "PaToH-Speed":      "D",
    "PaToH-Quality":    "P",
}


def configure_tufte_rc() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titlepad": 8.0,
        "axes.labelsize": 10.0,
        "axes.labelcolor": "#222222",
        "axes.titlecolor": "#111111",
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "axes.linewidth": 0.7,
        "axes.edgecolor": "#444444",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def style_axes(ax: plt.Axes, grid_axis: str | None = "y", offset_spines: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("bottom", "left"):
        if ax.spines[side].get_visible():
            ax.spines[side].set_color("#444444")
            ax.spines[side].set_linewidth(0.7)
            if offset_spines:
                ax.spines[side].set_position(("outward", 4))
    ax.set_axisbelow(True)
    ax.grid(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color="#cccccc", linewidth=0.45, alpha=0.55, linestyle="-")


def fval(row: dict[str, str], key: str, default: float = float("nan")) -> float:
    v = row.get(key, "")
    if v is None or v == "":
        return default
    try:
        return float(v)
    except ValueError:
        return default


def ival(row: dict[str, str], key: str, default: int = 0) -> int:
    v = row.get(key, "")
    if v is None or v == "":
        return default
    try:
        return int(float(v))
    except ValueError:
        return default


def load_rows(paths: list[str]) -> list[dict[str, str]]:
    files: list[Path] = []
    for p in paths:
        matches = glob.glob(p)
        if matches:
            files.extend(Path(m) for m in sorted(matches))
        elif Path(p).is_dir():
            files.extend(sorted(Path(p).glob("*.csv")))
        elif Path(p).is_file():
            files.append(Path(p))
    rows: list[dict[str, str]] = []
    for fp in files:
        with fp.open("r", newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


def format_k_ticks(x: float, _pos: int) -> str:
    if x <= 0:
        return ""
    if x >= 1e6:
        v = x / 1e6
        return f"{v:.0f}M" if abs(v - round(v)) < 1e-6 else f"{v:.1f}M"
    if x >= 1e3:
        v = x / 1e3
        return f"{v:.0f}k" if abs(v - round(v)) < 1e-6 else f"{v:.1f}k"
    return f"{x:.0f}"


def pick_rss_mb(row: dict[str, str]) -> float:
    os_r = fval(row, "os_peak_rss_mb")
    in_r = fval(row, "peak_rss_mb")
    if math.isfinite(os_r) and os_r > 0:
        return os_r
    return in_r


def plot_extreme_k_breakdown(rows: list[dict[str, str]], out_dir: Path, timeout_s: float) -> None:
    ek = [r for r in rows if r.get("experiment") == "extreme_k"]
    if not ek:
        return

    matrices = list(dict.fromkeys(r["matrix"] for r in ek))
    # Order by nnz ascending for visual narrative progression
    mat_nnz = {m: max(ival(r, "nnz") for r in ek if r["matrix"] == m) for m in matrices}
    matrices.sort(key=lambda m: mat_nnz[m])

    # Cap columns per figure to keep Tufte clarity (show up to 4 matrices cleanly)
    n_cols = len(matrices)
    fig_w = max(4.2 * n_cols, 6.2)
    fig, axes = plt.subplots(2, n_cols, figsize=(fig_w, 6.0), squeeze=False)

    # Determine max thread count present per matrix
    max_t = max((ival(r, "threads", 1) for r in ek), default=1)

    legend_handles: dict[str, mpl.artist.Artist] = {}

    for col_idx, mat in enumerate(matrices):
        ax_t = axes[0, col_idx]
        ax_d = axes[1, col_idx]
        mrows = [r for r in ek if r["matrix"] == mat]
        m_n = ival(mrows[0], "rows")
        m_nnz = ival(mrows[0], "nnz")
        k_vals = sorted({ival(r, "k") for r in mrows if ival(r, "k") >= 2})
        k_min = min(k_vals) if k_vals else 4
        k_max = max(k_vals) if k_vals else 64

        title = f"{mat}\n($N$={m_n/1e6:.2f}M, nnz={m_nnz/1e6:.1f}M)" if m_n >= 1e5 else (
            f"{mat}\n($N$={m_n:,}, nnz={m_nnz:,})"
        )
        ax_t.set_title(title, fontsize=9.8, pad=7)

        # ---- Flat reference lines for HALO-Block (k-independent) ----
        for t_pick, ls, lw, tag_suffix in [
            (max_t, "-", 2.0, f" ({max_t}T)" if max_t > 1 else ""),
            (1, "--", 1.3, " (1T)" if max_t > 1 else ""),
        ]:
            if t_pick == 1 and max_t == 1 and ls == "--":
                continue
            hb = [
                r for r in mrows
                if r["method"] == "HALO-Block" and ival(r, "threads", 1) == t_pick and r["status"] == "OK"
            ]
            if not hb:
                continue
            t_sec = max(fval(hb[0], "reorder_ms") / 1000.0, 1e-4)
            delta = fval(hb[0], "delta_hw")
            label = f"HALO-Block{tag_suffix}"
            line_t = ax_t.axhline(
                t_sec, color=PALETTE["HALO-Block"], linestyle=ls, linewidth=lw, zorder=4
            )
            if label not in legend_handles:
                legend_handles[label] = line_t
            if math.isfinite(delta):
                ax_d.axhline(
                    delta, color=PALETTE["HALO-Block"], linestyle=ls, linewidth=lw, zorder=4
                )

        # Original baseline density
        orig = [r for r in mrows if r["method"] == "Original" and r["status"] == "OK"]
        if orig:
            d0 = fval(orig[0], "delta_hw")
            if math.isfinite(d0):
                lo = ax_d.axhline(d0, color=PALETTE["Original"], linestyle=":", linewidth=1.2, zorder=2)
                if "Original (scrambled)" not in legend_handles:
                    legend_handles["Original (scrambled)"] = lo

        # ---- Swept k-way methods ----
        series_specs = [
            ("HALO-Part", max_t, f"HALO-Part ({max_t}T)" if max_t > 1 else "HALO-Part", "-"),
            ("Mt-KaHyPar-HG", max_t, f"Mt-KaHyPar HG ({max_t}T)" if max_t > 1 else "Mt-KaHyPar HG", "-"),
            ("Mt-KaHyPar-HG", 1, "Mt-KaHyPar HG (1T)", "--"),
            ("Mt-KaHyPar-Graph", max_t, f"Mt-KaHyPar Graph ({max_t}T)" if max_t > 1 else "Mt-KaHyPar Graph", ":"),
            ("PaToH-Speed", 1, "PaToH Speed (1T)", "-"),
            ("PaToH-Quality", 1, "PaToH Quality (1T)", "--"),
        ]
        seen_spec = set()
        for method, t_pick, label, ls in series_specs:
            if (method, t_pick) in seen_spec:
                continue
            seen_spec.add((method, t_pick))
            sub = [
                r for r in mrows
                if r["method"] == method and ival(r, "threads", 1) == t_pick
            ]
            if not sub:
                continue
            sub.sort(key=lambda r: ival(r, "k"))
            color = PALETTE.get(method, "#555555")
            marker = MARKERS.get(method, "o")

            ok_k, ok_t, ok_d = [], [], []
            tle_k, oom_k = [], []
            for r in sub:
                kv = ival(r, "k")
                st = r["status"]
                if st == "OK":
                    tv = fval(r, "reorder_ms") / 1000.0
                    dv = fval(r, "delta_hw")
                    if math.isfinite(tv) and tv > 0:
                        ok_k.append(kv)
                        ok_t.append(max(tv, 1e-4))
                        ok_d.append(dv)
                elif st == "TLE":
                    tle_k.append(kv)
                elif st == "OOM":
                    oom_k.append(kv)

            if ok_k:
                (ln,) = ax_t.plot(
                    ok_k, ok_t, color=color, linestyle=ls, marker=marker,
                    markersize=4.5, linewidth=1.35, markerfacecolor="white",
                    markeredgewidth=1.2, zorder=3,
                )
                if label not in legend_handles:
                    legend_handles[label] = ln
                valid_d = [(k, d) for k, d in zip(ok_k, ok_d) if math.isfinite(d)]
                if valid_d:
                    ax_d.plot(
                        [p[0] for p in valid_d],
                        [p[1] for p in valid_d],
                        color=color, linestyle=ls, marker=marker,
                        markersize=4.5, linewidth=1.35, markerfacecolor="white",
                        markeredgewidth=1.2, zorder=3,
                    )

            if tle_k:
                h_tle = ax_t.scatter(
                    tle_k, [timeout_s] * len(tle_k),
                    marker="^", s=46, facecolors="none", edgecolors=color, linewidths=1.3, zorder=6,
                )
                if "TLE (timeout)" not in legend_handles:
                    legend_handles["TLE (timeout)"] = h_tle
            if oom_k:
                h_oom = ax_t.scatter(
                    oom_k, [timeout_s * 0.75] * len(oom_k),
                    marker="x", s=46, color=color, linewidths=1.4, zorder=6,
                )
                if "OOM" not in legend_handles:
                    legend_handles["OOM"] = h_oom

        # Timeout reference line if any point hit TLE
        has_tle = any(r["status"] == "TLE" for r in mrows)
        if has_tle:
            ax_t.axhline(timeout_s, color="#aa3333", linestyle=":", linewidth=0.9, alpha=0.8)
            ax_t.text(k_min, timeout_s * 1.08, f"TLE ({timeout_s:.0f}s)", fontsize=7.5, color="#aa3333")

        for ax in (ax_t, ax_d):
            ax.set_xscale("log", base=2)
            ax.set_xlim(max(2, k_min * 0.7), k_max * 1.45)
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(format_k_ticks))
            style_axes(ax, grid_axis="y")

        ax_t.set_yscale("log")
        ax_d.set_xlabel("Target partitions $k$")
        if col_idx == 0:
            ax_t.set_ylabel("In-memory time (s)")
            ax_d.set_ylabel(r"Block density $\delta_{8\times 8}$")

    if legend_handles:
        fig.legend(
            legend_handles.values(),
            legend_handles.keys(),
            loc="lower center",
            bbox_to_anchor=(0.5, -0.05),
            ncol=min(4, len(legend_handles)),
            columnspacing=1.3,
            handlelength=2.0,
        )

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("pdf", "png"):
        out_path = out_dir / f"extreme_k_breakdown.{ext}"
        fig.savefig(out_path)
    plt.close(fig)
    print(f"[plot] Saved {out_dir / 'extreme_k_breakdown.{pdf,png}'}")


def plot_memory_and_pareto(rows: list[dict[str, str]], out_dir: Path) -> None:
    ek = [r for r in rows if r.get("experiment") == "extreme_k" and r["status"] == "OK"]
    if not ek:
        return

    matrices = list(dict.fromkeys(r["matrix"] for r in ek))
    max_t = max((ival(r, "threads", 1) for r in ek), default=1)

    # Pick the largest matrix for the RSS-vs-k curve, and aggregate all matrices for Pareto
    largest_mat = max(matrices, key=lambda m: max(ival(r, "nnz") for r in ek if r["matrix"] == m))

    fig, (ax_rss, ax_par) = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # ---- Left panel: Peak RSS (MB) vs. k on largest matrix ----
    mrows = [r for r in ek if r["matrix"] == largest_mat]
    k_vals = sorted({ival(r, "k") for r in mrows if ival(r, "k") >= 2})
    for method, t_pick, label, ls in [
        ("HALO-Block", max_t, f"HALO-Block ({max_t}T)", "-"),
        ("HALO-Part", max_t, f"HALO-Part ({max_t}T)", "-"),
        ("Mt-KaHyPar-HG", max_t, f"Mt-KaHyPar HG ({max_t}T)", "-"),
        ("PaToH-Speed", 1, "PaToH Speed (1T)", "--"),
        ("PaToH-Quality", 1, "PaToH Quality (1T)", ":"),
    ]:
        sub = [r for r in mrows if r["method"] == method and ival(r, "threads", 1) == t_pick]
        if not sub:
            continue
        color = PALETTE.get(method, "#555555")
        marker = MARKERS.get(method, "o")
        if method == "HALO-Block":
            rss = pick_rss_mb(sub[0])
            if math.isfinite(rss) and rss > 0:
                ax_rss.axhline(rss, color=color, linestyle=ls, linewidth=2.0, label=label)
        else:
            sub.sort(key=lambda r: ival(r, "k"))
            xs = [ival(r, "k") for r in sub if pick_rss_mb(r) > 0]
            ys = [pick_rss_mb(r) for r in sub if pick_rss_mb(r) > 0]
            if xs:
                ax_rss.plot(
                    xs, ys, color=color, linestyle=ls, marker=marker,
                    markersize=4.5, linewidth=1.35, markerfacecolor="white",
                    markeredgewidth=1.2, label=label,
                )

    ax_rss.set_xscale("log", base=2)
    ax_rss.set_yscale("log")
    if k_vals:
        ax_rss.set_xlim(max(2, min(k_vals) * 0.7), max(k_vals) * 1.45)
    ax_rss.xaxis.set_major_formatter(mticker.FuncFormatter(format_k_ticks))
    ax_rss.yaxis.set_major_formatter(mticker.FuncFormatter(format_k_ticks))
    ax_rss.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_rss.set_xlabel("Target partitions $k$")
    ax_rss.set_ylabel("Peak RSS (MB)")
    ax_rss.set_title(f"Memory Footprint vs. $k$ ({largest_mat})")
    style_axes(ax_rss, grid_axis="y")
    ax_rss.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.26),
        ncol=2, fontsize=8.0, columnspacing=1.0,
    )

    # ---- Right panel: Quality-Runtime Pareto (best delta_{8x8} per method & matrix) ----
    # Normalize runtime to HALO-Block (1.0x) and delta to HALO-Block (1.0x) when multiple matrices exist,
    # or plot raw seconds vs. delta_{8x8} directly when a single matrix is present.
    multi = len(matrices) > 1
    hb_ref: dict[str, tuple[float, float]] = {}
    for mat in matrices:
        hb = [
            r for r in ek
            if r["matrix"] == mat and r["method"] == "HALO-Block" and ival(r, "threads", 1) == max_t
        ]
        if hb:
            hb_ref[mat] = (max(fval(hb[0], "reorder_ms"), 1e-3), max(fval(hb[0], "delta_hw"), 1e-6))

    plotted_labels: set[str] = set()
    for method in ["HALO-Block", "HALO-Part", "Mt-KaHyPar-HG", "Mt-KaHyPar-Graph", "PaToH-Speed", "PaToH-Quality"]:
        t_pick = 1 if method.startswith("PaToH") else max_t
        xs, ys = [], []
        for mat in matrices:
            sub = [
                r for r in ek
                if r["matrix"] == mat and r["method"] == method and ival(r, "threads", 1) == t_pick
                and math.isfinite(fval(r, "delta_hw")) and fval(r, "reorder_ms") > 0
            ]
            if not sub:
                continue
            # Best feasible point (highest delta_{8x8}) for this method on this matrix
            best = max(sub, key=lambda r: fval(r, "delta_hw"))
            if multi and mat in hb_ref:
                xs.append(fval(best, "reorder_ms") / hb_ref[mat][0])
                ys.append(fval(best, "delta_hw") / hb_ref[mat][1])
            else:
                xs.append(fval(best, "reorder_ms") / 1000.0)
                ys.append(fval(best, "delta_hw"))
        if xs:
            lbl = method if method not in plotted_labels else None
            plotted_labels.add(method)
            ax_par.scatter(
                xs, ys, color=PALETTE.get(method, "#555555"),
                marker=MARKERS.get(method, "o"), s=52, alpha=0.88,
                edgecolors="white", linewidths=0.6, label=lbl, zorder=4,
            )

    ax_par.set_xscale("log")
    if multi:
        ax_par.axvline(1.0, color="#888888", linestyle=":", linewidth=0.9)
        ax_par.axhline(1.0, color="#888888", linestyle=":", linewidth=0.9)
        ax_par.set_xlabel("Runtime relative to HALO-Block (lower is faster)")
        ax_par.set_ylabel(r"Relative $\delta_{8\times 8}$ vs. HALO-Block")
        ax_par.set_title("Quality–Runtime Pareto Across Matrices")
    else:
        ax_par.set_xlabel("In-memory runtime (s, lower is faster)")
        ax_par.set_ylabel(r"Best achieved $\delta_{8\times 8}$")
        ax_par.set_title(f"Quality–Runtime Pareto ({matrices[0]})")
    style_axes(ax_par, grid_axis="both")
    ax_par.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.26),
        ncol=3, fontsize=8.0, columnspacing=0.9,
    )

    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"extreme_k_memory_pareto.{ext}")
    plt.close(fig)
    print(f"[plot] Saved {out_dir / 'extreme_k_memory_pareto.{pdf,png}'}")


def plot_strong_scaling(rows: list[dict[str, str]], out_dir: Path) -> None:
    ss = [r for r in rows if r.get("experiment") == "strong_scaling" and r["status"] == "OK"]
    if not ss:
        return

    matrices = list(dict.fromkeys(r["matrix"] for r in ss))
    target_mat = max(matrices, key=lambda m: max(ival(r, "nnz") for r in ss if r["matrix"] == m))
    mrows = [r for r in ss if r["matrix"] == target_mat]
    threads = sorted({ival(r, "threads", 1) for r in mrows})
    if len(threads) < 2:
        return

    fig, (ax_tp, ax_ph) = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # ---- Left: Throughput (Mnnz/s) vs Threads ----
    grouped: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for r in mrows:
        tp = fval(r, "throughput_mnnz_s")
        if math.isfinite(tp) and tp > 0:
            key = (r["method"], r["k_label"])
            grouped[key].append((ival(r, "threads", 1), tp))

    for (method, k_lbl), pts in sorted(grouped.items()):
        pts.sort()
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        color = PALETTE.get(method, "#555555")
        marker = MARKERS.get(method, "o")
        lbl = f"{method}" if method == "HALO-Block" else f"{method} (k={k_lbl})"
        ax_tp.plot(
            xs, ys, color=color, marker=marker, markersize=4.8,
            linewidth=1.5, markerfacecolor="white", markeredgewidth=1.2, label=lbl,
        )

    ax_tp.set_xscale("log", base=2)
    ax_tp.set_xticks(threads)
    ax_tp.set_xticklabels([str(t) for t in threads])
    ax_tp.set_xlabel("Threads $T$")
    ax_tp.set_ylabel("Throughput (Mnnz/s)")
    ax_tp.set_title(f"Strong Scaling Throughput ({target_mat})")
    style_axes(ax_tp, grid_axis="y")
    ax_tp.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.20),
        ncol=2, fontsize=8.0, columnspacing=1.0,
    )

    # ---- Right: HALO-Block per-phase breakdown ----
    hb = sorted(
        [r for r in mrows if r["method"] == "HALO-Block"],
        key=lambda r: ival(r, "threads", 1),
    )
    if hb:
        t_labels = [str(ival(r, "threads", 1)) for r in hb]
        x = np.arange(len(hb))
        sketch = np.array([max(0.0, fval(r, "sketch_ms", 0.0)) for r in hb])
        wave = np.array([max(0.0, fval(r, "wave_ms", 0.0)) for r in hb])
        pack = np.array([max(0.0, fval(r, "pack_ms", 0.0)) for r in hb])
        total = np.array([max(0.0, fval(r, "reorder_ms", 0.0)) for r in hb])
        other = np.maximum(0.0, total - (sketch + wave + pack))

        w = 0.50
        ax_ph.bar(x, sketch, w, color="#1f4e79", label="Sketching (parallel)")
        ax_ph.bar(x, wave, w, bottom=sketch, color="#5b8db8", label="Wavefront traversal")
        ax_ph.bar(x, pack, w, bottom=sketch + wave, color="#2e7d5b", label="Bottom-K packing")
        if np.any(other > 0.05 * np.maximum(total, 1e-6)):
            ax_ph.bar(x, other, w, bottom=sketch + wave + pack, color="#b8c4cc", label="Guard / refinement")

        ax_ph.set_xticks(x)
        ax_ph.set_xticklabels(t_labels)
        ax_ph.set_xlabel("Threads $T$")
        ax_ph.set_ylabel("Median in-memory time (ms)")
        ax_ph.set_title(f"HALO-Block Stage Breakdown ({target_mat})")
        style_axes(ax_ph, grid_axis="y")
        ax_ph.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.20),
            ncol=2, fontsize=8.0, columnspacing=1.0,
        )

    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"strong_scaling_throughput.{ext}")
    plt.close(fig)
    print(f"[plot] Saved {out_dir / 'strong_scaling_throughput.{pdf,png}'}")


def print_summary_table(rows: list[dict[str, str]]) -> None:
    ek = [r for r in rows if r.get("experiment") == "extreme_k"]
    if not ek:
        return
    print("\n### Extreme-k Summary Table")
    print("| Matrix | Method | T | k | eps | Status | Reorder (ms) | Peak RSS (MB) | delta_8x8 | Psi | KM1 |")
    print("|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|")
    for r in ek:
        rss = pick_rss_mb(r)
        rss_s = f"{rss:.1f}" if math.isfinite(rss) else "-"
        t_s = f"{fval(r, 'reorder_ms'):.2f}" if r.get("reorder_ms") else "-"
        d_s = f"{fval(r, 'delta_hw'):.4f}" if r.get("delta_hw") else "-"
        p_s = f"{fval(r, 'psi'):.3f}" if r.get("psi") else "-"
        km1_s = r.get("km1_cut") or "-"
        print(
            f"| {r['matrix']} | {r['method']} | {r['threads']} | {r['k_label']} | "
            f"{r['epsilon']} | {r['status']} | {t_s} | {rss_s} | {d_s} | {p_s} | {km1_s} |"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Tufte Extreme-k & Strong-Scaling plots")
    ap.add_argument(
        "--csv",
        nargs="+",
        default=[str(ROOT / "results" / "extreme_k_scaling.csv")],
        help="Input CSV file(s), glob(s), or directory of per-matrix CSVs",
    )
    ap.add_argument("--out-dir", default=str(ROOT / "plots" / "extreme_k"), help="Output plot directory")
    ap.add_argument("--timeout", type=float, default=600.0, help="Timeout ceiling (s) for TLE markers")
    args = ap.parse_args()

    rows = load_rows(args.csv)
    if not rows:
        print("No rows loaded from input CSV(s).", flush=True)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_tufte_rc()

    plot_extreme_k_breakdown(rows, out_dir, args.timeout)
    plot_memory_and_pareto(rows, out_dir)
    plot_strong_scaling(rows, out_dir)
    print_summary_table(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
