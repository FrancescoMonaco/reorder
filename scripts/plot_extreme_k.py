#!/usr/bin/env python3
"""
Tufte-Styled Publication Figures & LaTeX Tables for Extreme-k & Strong Scaling
==============================================================================
Reads one or more CSV files produced by `scripts/run_extreme_k.py` and
generates clean, uncluttered, serif Tufte-styled PDF (vector) and 300-DPI PNG
figures plus drop-in `booktabs` LaTeX tables in `plots/extreme_k/`:

  1. extreme_k_breakdown_main.{pdf,png}
       2-row x 4-column main-paper grid (coPapersCiteseer, Long_Coup_dt0,
       nlpkkt120, wb-edu — or all matrices if <= 4):
         Row 1: Pure in-memory time (s, log scale) vs. k, with k-independent
                HALO-Block horizontal bands and explicit TLE/OOM markers.
         Row 2: Achieved 8x8 block density delta_{8x8} vs. k.
  2. extreme_k_breakdown_appendix.{pdf,png}
       Companion 2-row x 3-column grid for remaining matrices (nd12k,
       ljournal-2008, kron_g500-logn20) when > 4 matrices are present.
  3. extreme_k_memory_pareto.{pdf,png}
       Two-panel figure:
         Left:  Peak RSS (GB, log scale) vs. k across all methods.
         Right: Quality-Runtime Pareto frontier normalized to HALO-Block.
  4. strong_scaling_throughput.{pdf,png}
       Two-panel figure (when strong_scaling rows are present):
         Left:  Throughput (Mnnz/s) vs. threads T (solid k=64, dashed k=1024).
         Right: HALO-Block per-stage latency breakdown across T with Amdahl
                annotations.
  5. extreme_k_tables.tex
       Drop-in `booktabs` LaTeX tables (Extreme-k headline + Strong Scaling).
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

# Muted Tufte / publication palette (unified with plot_gnn_ogb.py & plot_spmm_amortization.py)
PALETTE = {
    "HALO-Block":            "#1b4965",  # deep slate blue
    "HALO-Part":             "#2c6e91",  # medium slate blue
    "Mt-KaHyPar-HG":         "#b03a2e",  # muted crimson
    "Mt-KaHyPar-HG-Default": "#c85a32",  # burnt terracotta
    "Mt-KaHyPar-Graph":      "#d97706",  # warm amber
    "METIS":                 "#8c564b",  # muted umber
    "PaToH-Speed":           "#7b6d8d",  # muted plum
    "PaToH-Quality":         "#524175",  # deep plum
    "RCM":                   "#6b8e23",  # muted olive
    "Rabbit":                "#0f766e",  # muted teal
    "Original":              "#64748b",  # cool slate grey
}

MARKERS = {
    "HALO-Block":            "o",
    "HALO-Part":             "s",
    "Mt-KaHyPar-HG":         "^",
    "Mt-KaHyPar-HG-Default": "*",
    "Mt-KaHyPar-Graph":      "v",
    "METIS":                 "X",
    "PaToH-Speed":           "D",
    "PaToH-Quality":         "P",
    "RCM":                   "<",
    "Rabbit":                ">",
}

DEFAULT_MAIN_MATRICES = [
    "coPapersCiteseer",
    "Long_Coup_dt0",
    "nlpkkt120",
    "wb-edu",
]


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
        "xtick.labelsize": 10.2,
        "ytick.labelsize": 10.2,
        "legend.fontsize": 9.8,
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


def geomean(xs: list[float]) -> float:
    vals = [x for x in xs if x > 0 and math.isfinite(x)]
    if not vals:
        return float("nan")
    return float(math.exp(sum(math.log(x) for x in vals) / len(vals)))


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
    # Crisp human-readable power-of-2 labels (4, 64, 1k, 16k, 256k, 1M)
    known = {
        1024: "1k", 2048: "2k", 4096: "4k", 8192: "8k", 16384: "16k",
        32768: "32k", 65536: "64k", 131072: "128k", 262144: "256k",
        524288: "512k", 1048576: "1M",
    }
    xi = int(round(x))
    if xi in known:
        return known[xi]
    if x >= 1e6:
        v = x / 1e6
        return f"{v:.0f}M" if abs(v - round(v)) < 0.08 else f"{v:.1f}M"
    if x >= 1e3:
        v = x / 1e3
        return f"{v:.0f}k" if abs(v - round(v)) < 0.08 else f"{v:.1f}k"
    return f"{x:.0f}"


def format_plain_num(x: float, _pos: int) -> str:
    if x <= 0:
        return ""
    if x >= 1000:
        return f"{x/1000:.0f}k"
    if x >= 1:
        return f"{x:.0f}" if abs(x - round(x)) < 1e-4 else f"{x:.1f}"
    if x >= 0.099:
        return f"{x:.1f}"
    return f"{x:.2f}"


def format_mult_x(x: float, _pos: int) -> str:
    if x <= 0:
        return ""
    if x >= 1000:
        return f"{x/1000:.0f}k×"
    if x >= 1:
        return f"{x:.0f}×"
    return f"{x:.1f}×"


def pick_rss_mb(row: dict[str, str]) -> float:
    os_r = fval(row, "os_peak_rss_mb")
    in_r = fval(row, "peak_rss_mb")
    if math.isfinite(os_r) and os_r > 0:
        return os_r
    return in_r


def choose_clean_k_ticks(k_min: int, k_max: int) -> list[int]:
    """Select sparse, non-overlapping power-of-2/4 ticks for log-k axes."""
    if k_max <= 128:
        cands = [4, 16, 64]
    elif k_max <= 8192:
        cands = [4, 32, 256, 4096]
    elif k_max <= 100000:
        cands = [4, 64, 1024, 16384]
    elif k_max <= 600000:
        cands = [4, 64, 1024, 16384, 262144]
    else:
        cands = [4, 64, 1024, 16384, 1048576]
    ticks = [c for c in cands if k_min * 0.8 <= c <= k_max * 1.15]
    return ticks if ticks else [k_min, k_max]


def render_breakdown_grid(
    ek: list[dict[str, str]],
    matrices: list[str],
    out_stem: Path,
    timeout_s: float,
) -> None:
    if not matrices:
        return
    n_cols = len(matrices)
    fig_w = max(3.35 * n_cols, 6.4)
    fig, axes = plt.subplots(2, n_cols, figsize=(fig_w, 5.4), squeeze=False)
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

        if m_n >= 1e6:
            sub_t = f"($N$={m_n/1e6:.2f}M, nnz={m_nnz/1e6:.1f}M)"
        elif m_n >= 1e5:
            sub_t = f"($N$={m_n/1e3:.0f}k, nnz={m_nnz/1e6:.1f}M)"
        else:
            sub_t = f"($N$={m_n:,}, nnz={m_nnz/1e6:.1f}M)" if m_nnz >= 1e6 else f"($N$={m_n:,}, nnz={m_nnz:,})"
        ax_t.set_title(f"{mat}\n{sub_t}", fontsize=11.0, fontweight="bold", pad=8)

        # ---- Flat reference lines for HALO-Block (k-independent) ----
        for t_pick, ls, lw, tag_suffix in [
            (max_t, "-", 2.1, f" ({max_t}T)" if max_t > 1 else ""),
            (1, "--", 1.25, " (1T)" if max_t > 1 else ""),
        ]:
            if t_pick == 1 and max_t == 1 and ls == "--":
                continue
            hb = [
                r for r in mrows
                if r["method"] == "HALO-Block" and ival(r, "threads", 1) == t_pick and r["status"] == "OK"
            ]
            if not hb:
                continue
            t_sec = max(fval(hb[0], "reorder_ms") / 1000.0, 1e-3)
            delta = fval(hb[0], "delta_hw")
            label = f"HALO-Block{tag_suffix}"
            line_t = ax_t.axhline(
                t_sec, color=PALETTE["HALO-Block"], linestyle=ls, linewidth=lw, zorder=4
            )
            if label not in legend_handles:
                legend_handles[label] = line_t
            if math.isfinite(delta) and t_pick == max_t:
                ax_d.axhline(
                    delta, color=PALETTE["HALO-Block"], linestyle="-", linewidth=2.1, zorder=4
                )

        # Original baseline density
        orig = [r for r in mrows if r["method"] == "Original" and r["status"] == "OK"]
        if orig:
            d0 = fval(orig[0], "delta_hw")
            if math.isfinite(d0):
                lo = ax_d.axhline(d0, color=PALETTE["Original"], linestyle=":", linewidth=1.1, zorder=2)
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
            sub = [r for r in mrows if r["method"] == method and ival(r, "threads", 1) == t_pick]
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
                        ok_t.append(max(tv, 1e-3))
                        ok_d.append(dv)
                elif st == "TLE":
                    tle_k.append(kv)
                elif st == "OOM":
                    oom_k.append(kv)

            if ok_k:
                (ln,) = ax_t.plot(
                    ok_k, ok_t, color=color, linestyle=ls, marker=marker,
                    markersize=4.0, linewidth=1.25, markerfacecolor="white",
                    markeredgewidth=1.1, zorder=3,
                )
                if label not in legend_handles:
                    legend_handles[label] = ln
                valid_d = [(k, d) for k, d in zip(ok_k, ok_d) if math.isfinite(d)]
                if valid_d and not (method == "Mt-KaHyPar-HG" and t_pick == 1 and max_t > 1):
                    # Omit redundant 1T Mt-KaHyPar density curve (identical to 64T where both finish)
                    ax_d.plot(
                        [p[0] for p in valid_d],
                        [p[1] for p in valid_d],
                        color=color, linestyle=ls, marker=marker,
                        markersize=4.0, linewidth=1.25, markerfacecolor="white",
                        markeredgewidth=1.1, zorder=3,
                    )

            if tle_k:
                h_tle = ax_t.scatter(
                    tle_k, [timeout_s] * len(tle_k),
                    marker="^", s=44, facecolors="none", edgecolors=color, linewidths=1.25, zorder=6,
                )
                if "TLE (600 s)" not in legend_handles:
                    legend_handles["TLE (600 s)"] = h_tle
            if oom_k:
                h_oom = ax_t.scatter(
                    oom_k, [timeout_s * 0.78] * len(oom_k),
                    marker="x", s=44, color=color, linewidths=1.35, zorder=6,
                )
                if "OOM" not in legend_handles:
                    legend_handles["OOM"] = h_oom

        has_tle = any(r["status"] == "TLE" for r in mrows)
        if has_tle:
            ax_t.axhline(timeout_s, color="#aa3333", linestyle=":", linewidth=0.85, alpha=0.75)
            ax_t.text(
                k_min * 0.95, timeout_s * 1.12, f"TLE ({timeout_s:.0f} s)",
                fontsize=9.2, color="#b03a2e", va="bottom",
            )

        ticks = choose_clean_k_ticks(k_min, k_max)
        for ax in (ax_t, ax_d):
            ax.set_xscale("log", base=2)
            ax.set_xlim(max(2, k_min * 0.65), k_max * 1.55)
            ax.set_xticks(ticks)
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(format_k_ticks))
            ax.xaxis.set_minor_locator(mticker.NullLocator())
            style_axes(ax, grid_axis="y")

        ax_t.set_yscale("log")
        ax_t.set_ylim(top=timeout_s * 1.85)
        ax_t.yaxis.set_major_formatter(mticker.FuncFormatter(format_plain_num))
        ax_t.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax_d.set_xlabel("Target partitions $k$")
        if col_idx == 0:
            ax_t.set_ylabel("In-memory time (s)")
            ax_d.set_ylabel(r"Block density $\delta_{8\times 8}$")

    if legend_handles:
        fig.legend(
            legend_handles.values(),
            legend_handles.keys(),
            loc="lower center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=min(5, len(legend_handles)),
            columnspacing=1.2,
            handlelength=1.9,
        )

    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out_stem.with_suffix(f".{ext}"))
    plt.close(fig)
    print(f"[plot] Saved {out_stem}.{{pdf,png}}")


def plot_extreme_k_breakdown(
    rows: list[dict[str, str]],
    out_dir: Path,
    timeout_s: float,
    main_matrices: list[str] | None = None,
) -> None:
    ek = [r for r in rows if r.get("experiment") == "extreme_k"]
    if not ek:
        return

    all_mats = list(dict.fromkeys(r["matrix"] for r in ek))
    mat_nnz = {m: max(ival(r, "nnz") for r in ek if r["matrix"] == m) for m in all_mats}
    all_mats.sort(key=lambda m: mat_nnz[m])

    if len(all_mats) <= 4:
        render_breakdown_grid(ek, all_mats, out_dir / "extreme_k_breakdown", timeout_s)
        return

    req_main = main_matrices if main_matrices else DEFAULT_MAIN_MATRICES
    main_sel = [m for m in req_main if m in all_mats]
    if len(main_sel) < 2:
        main_sel = all_mats[:4]
    app_sel = [m for m in all_mats if m not in main_sel]

    render_breakdown_grid(ek, main_sel, out_dir / "extreme_k_breakdown_main", timeout_s)
    if app_sel:
        render_breakdown_grid(ek, app_sel, out_dir / "extreme_k_breakdown_appendix", timeout_s)


def plot_memory_and_pareto(
    rows: list[dict[str, str]],
    out_dir: Path,
    rss_matrix: str | None = None,
) -> None:
    ek = [r for r in rows if r.get("experiment") == "extreme_k" and r["status"] == "OK"]
    if not ek:
        return

    matrices = list(dict.fromkeys(r["matrix"] for r in ek))
    max_t = max((ival(r, "threads", 1) for r in ek), default=1)

    if rss_matrix and rss_matrix in matrices:
        target_mat = rss_matrix
    elif "wb-edu" in matrices:
        target_mat = "wb-edu"
    else:
        target_mat = max(matrices, key=lambda m: max(ival(r, "nnz") for r in ek if r["matrix"] == m))

    fig, (ax_rss, ax_par) = plt.subplots(1, 2, figsize=(10.6, 3.85))

    # ---- Left panel: Peak RSS (GB) vs. k ----
    mrows = [r for r in ek if r["matrix"] == target_mat]
    k_vals = sorted({ival(r, "k") for r in mrows if ival(r, "k") >= 2})
    for method, t_pick, label, ls in [
        ("HALO-Block", max_t, f"HALO-Block ({max_t}T)", "-"),
        ("HALO-Part", max_t, f"HALO-Part ({max_t}T)", "-"),
        ("Mt-KaHyPar-HG", max_t, f"Mt-KaHyPar HG ({max_t}T)", "-"),
        ("Mt-KaHyPar-Graph", max_t, f"Mt-KaHyPar Graph ({max_t}T)", ":"),
        ("PaToH-Speed", 1, "PaToH Speed (1T)", "--"),
    ]:
        sub = [r for r in mrows if r["method"] == method and ival(r, "threads", 1) == t_pick]
        if not sub:
            continue
        color = PALETTE.get(method, "#555555")
        marker = MARKERS.get(method, "o")
        if method == "HALO-Block":
            rss_gb = pick_rss_mb(sub[0]) / 1024.0
            if math.isfinite(rss_gb) and rss_gb > 0:
                ax_rss.axhline(rss_gb, color=color, linestyle=ls, linewidth=2.1, label=label, zorder=4)
        else:
            sub.sort(key=lambda r: ival(r, "k"))
            xs = [ival(r, "k") for r in sub if pick_rss_mb(r) > 0]
            ys = [pick_rss_mb(r) / 1024.0 for r in sub if pick_rss_mb(r) > 0]
            if xs:
                ax_rss.plot(
                    xs, ys, color=color, linestyle=ls, marker=marker,
                    markersize=4.2, linewidth=1.35, markerfacecolor="white",
                    markeredgewidth=1.15, label=label, zorder=3,
                )

    ax_rss.set_xscale("log", base=2)
    ax_rss.set_yscale("log")
    if k_vals:
        ticks = choose_clean_k_ticks(min(k_vals), max(k_vals))
        ax_rss.set_xlim(max(2, min(k_vals) * 0.65), max(k_vals) * 1.55)
        ax_rss.set_xticks(ticks)
    ax_rss.xaxis.set_major_formatter(mticker.FuncFormatter(format_k_ticks))
    ax_rss.xaxis.set_minor_locator(mticker.NullLocator())
    rss_ticks = [t for t in [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]
                 if ax_rss.get_ylim()[0] * 0.8 <= t <= ax_rss.get_ylim()[1] * 1.25]
    if rss_ticks:
        ax_rss.set_yticks(rss_ticks)
    ax_rss.yaxis.set_major_formatter(mticker.FuncFormatter(format_plain_num))
    ax_rss.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_rss.set_xlabel("Target partitions $k$")
    ax_rss.set_ylabel("Peak RSS (GB)")
    ax_rss.set_title(f"Peak Memory vs. $k$ ({target_mat})")
    style_axes(ax_rss, grid_axis="y")
    ax_rss.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.24),
        ncol=2, fontsize=9.6, columnspacing=1.0,
    )

    # ---- Right panel: Quality-Runtime Pareto (normalized to HALO-Block) ----
    multi = len(matrices) > 1
    hb_ref: dict[str, tuple[float, float]] = {}
    for mat in matrices:
        hb = [
            r for r in ek
            if r["matrix"] == mat and r["method"] == "HALO-Block" and ival(r, "threads", 1) == max_t
        ]
        if hb:
            hb_ref[mat] = (max(fval(hb[0], "reorder_ms"), 1e-3), max(fval(hb[0], "delta_hw"), 1e-6))

    nd12k_pt: tuple[float, float] | None = None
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
            best = max(sub, key=lambda r: fval(r, "delta_hw"))
            if multi and mat in hb_ref:
                rx = fval(best, "reorder_ms") / hb_ref[mat][0]
                ry = fval(best, "delta_hw") / hb_ref[mat][1]
                xs.append(rx)
                ys.append(ry)
                if mat == "nd12k" and method == "Mt-KaHyPar-HG":
                    nd12k_pt = (rx, ry)
            else:
                xs.append(fval(best, "reorder_ms") / 1000.0)
                ys.append(fval(best, "delta_hw"))
        if xs:
            size = 70 if method == "HALO-Block" else 48
            ax_par.scatter(
                xs, ys, color=PALETTE.get(method, "#555555"),
                marker=MARKERS.get(method, "o"), s=size, alpha=0.88,
                edgecolors="white", linewidths=0.6, label=method, zorder=5 if method == "HALO-Block" else 4,
            )

    ax_par.set_xscale("log")
    if multi:
        ax_par.axvline(1.0, color="#777777", linestyle=":", linewidth=0.9, zorder=2)
        ax_par.axhline(1.0, color="#777777", linestyle=":", linewidth=0.9, zorder=2)
        ax_par.xaxis.set_major_formatter(mticker.FuncFormatter(format_mult_x))
        ax_par.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax_par.annotate(
            "HALO-Block\n(1×, 1.00)",
            xy=(1.0, 1.0), xytext=(1.7, 1.24),
            fontsize=9.5, color=PALETTE["HALO-Block"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["HALO-Block"], lw=0.75, shrinkA=2, shrinkB=4),
        )
        if nd12k_pt is not None and nd12k_pt[1] > 1.3:
            ax_par.set_ylim(top=max(ax_par.get_ylim()[1], nd12k_pt[1] * 1.14))
            ax_par.annotate(
                "nd12k\n($N$=36k, $\\bar{d}$=395)",
                xy=nd12k_pt, xytext=(nd12k_pt[0] * 0.12, nd12k_pt[1] - 0.22),
                fontsize=9.2, color="#475569",
                arrowprops=dict(arrowstyle="->", color="#777777", lw=0.7, shrinkA=2, shrinkB=4),
            )
        ax_par.set_xlabel("Runtime relative to HALO-Block (lower is faster)")
        ax_par.set_ylabel(r"Relative $\delta_{8\times 8}$ vs. HALO-Block")
        ax_par.set_title("Quality–Runtime Pareto Across All 7 Matrices")
    else:
        ax_par.set_xlabel("In-memory runtime (s, lower is faster)")
        ax_par.set_ylabel(r"Best achieved $\delta_{8\times 8}$")
        ax_par.set_title(f"Quality–Runtime Pareto ({matrices[0]})")
    style_axes(ax_par, grid_axis="both")
    ax_par.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.24),
        ncol=3, fontsize=9.6, columnspacing=0.9,
    )

    fig.tight_layout(rect=(0, 0.11, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"extreme_k_memory_pareto.{ext}")
    plt.close(fig)
    print(f"[plot] Saved {out_dir / 'extreme_k_memory_pareto.{pdf,png}'}")


def plot_strong_scaling(
    rows: list[dict[str, str]],
    out_dir: Path,
    scale_matrix: str | None = None,
) -> None:
    ss = [r for r in rows if r.get("experiment") == "strong_scaling" and r["status"] == "OK"]
    if not ss:
        return

    matrices = list(dict.fromkeys(r["matrix"] for r in ss))
    if scale_matrix and scale_matrix in matrices:
        target_mat = scale_matrix
    elif "nlpkkt120" in matrices:
        target_mat = "nlpkkt120"
    else:
        target_mat = max(matrices, key=lambda m: max(ival(r, "nnz") for r in ss if r["matrix"] == m))

    mrows = [r for r in ss if r["matrix"] == target_mat]
    threads = sorted({ival(r, "threads", 1) for r in mrows})
    if len(threads) < 2:
        return

    fig, (ax_tp, ax_ph) = plt.subplots(1, 2, figsize=(10.6, 3.85))

    # ---- Left: Throughput (Mnnz/s) vs Threads ----
    grouped: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for r in mrows:
        tp = fval(r, "throughput_mnnz_s")
        if math.isfinite(tp) and tp > 0:
            grouped[(r["method"], r["k_label"])].append((ival(r, "threads", 1), tp))

    ordered_keys = sorted(
        grouped.keys(),
        key=lambda x: (0 if x[0] == "HALO-Block" else (1 if x[0] == "HALO-Part" else 2), x[1]),
    )
    for method, k_lbl in ordered_keys:
        pts = sorted(grouped[(method, k_lbl)])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        color = PALETTE.get(method, "#555555")
        marker = MARKERS.get(method, "o")
        is_large_k = (k_lbl == "1024")
        ls = "--" if is_large_k else "-"
        lw = 2.0 if method == "HALO-Block" else 1.35
        lbl = "HALO-Block" if method == "HALO-Block" else f"{method} ($k$={k_lbl})"
        ax_tp.plot(
            xs, ys, color=color, linestyle=ls, marker=marker, markersize=4.6,
            linewidth=lw, markerfacecolor="white", markeredgewidth=1.2, label=lbl,
        )
        if method == "HALO-Block" and len(pts) >= 2:
            spd = ys[-1] / max(ys[0], 1e-6)
            ax_tp.annotate(
                f"{ys[-1]:.0f} Mnnz/s ({spd:.1f}×)",
                xy=(xs[-1], ys[-1]), xytext=(xs[-1] * 0.14, ys[-1] * 1.07),
                fontsize=9.6, color=color, fontweight="bold",
            )

    ax_tp.set_ylim(bottom=0, top=ax_tp.get_ylim()[1] * 1.16)

    ax_tp.set_xscale("log", base=2)
    ax_tp.set_xticks(threads)
    ax_tp.set_xticklabels([str(t) for t in threads])
    ax_tp.xaxis.set_minor_locator(mticker.NullLocator())
    ax_tp.set_xlabel("Threads $T$")
    ax_tp.set_ylabel("Throughput (Mnnz/s)")
    ax_tp.set_title(f"Strong Scaling Throughput ({target_mat})")
    style_axes(ax_tp, grid_axis="y")
    ax_tp.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.24),
        ncol=2, fontsize=9.6, columnspacing=1.0,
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

        w = 0.52
        ax_ph.bar(x, sketch, w, color="#1f4e79", label="Sketching (parallel)")
        ax_ph.bar(x, wave, w, bottom=sketch, color="#6d9bc3", label="Wavefront (serial)")
        ax_ph.bar(x, pack, w, bottom=sketch + wave, color="#2e7d5b", label="Bottom-K packing (parallel)")
        if np.any(other > 0.03 * np.maximum(total, 1e-6)):
            ax_ph.bar(x, other, w, bottom=sketch + wave + pack, color="#c4ccd4", label="Guard / count (parallel)")

        # Amdahl annotation on the rightmost bar
        if len(hb) >= 2 and total[-1] > 0:
            wave_pct = 100.0 * wave[-1] / total[-1]
            sk_spd = sketch[0] / max(sketch[-1], 1e-3)
            pk_spd = pack[0] / max(pack[-1], 1e-3)
            ax_ph.annotate(
                f"Wavefront: {wave_pct:.0f}% (serial)\nSketch {sk_spd:.1f}×, Pack {pk_spd:.1f}×",
                xy=(x[-1], total[-1]),
                xytext=(x[max(0, len(x) - 3)] - 0.4, total[0] * 0.58),
                fontsize=9.4, color="#1f2937",
                arrowprops=dict(arrowstyle="->", color="#666666", lw=0.75, shrinkA=2, shrinkB=4),
            )

        ax_ph.set_xticks(x)
        ax_ph.set_xticklabels(t_labels)
        ax_ph.set_xlabel("Threads $T$")
        ax_ph.set_ylabel("Median in-memory time (ms)")
        ax_ph.set_title(f"HALO-Block Stage Breakdown ({target_mat})")
        style_axes(ax_ph, grid_axis="y")
        ax_ph.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.24),
            ncol=2, fontsize=9.6, columnspacing=1.0,
        )

    fig.tight_layout(rect=(0, 0.11, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"strong_scaling_throughput.{ext}")
    plt.close(fig)
    print(f"[plot] Saved {out_dir / 'strong_scaling_throughput.{pdf,png}'}")


def plot_partitioning_summary(
    rows: list[dict[str, str]],
    out_dir: Path,
) -> None:
    ek = [r for r in rows if r.get("experiment") == "extreme_k" and r["status"] == "OK"]
    if not ek:
        return

    max_t = max((ival(r, "threads", 1) for r in ek), default=1)
    ks_sweep = [4, 16, 64, 256, 1024, 4096, 16384, 65536]
    mats = sorted({r["matrix"] for r in ek})

    # Index by (matrix, method, threads, k)
    idx: dict[tuple[str, str, int, int], dict[str, str]] = {}
    for r in ek:
        idx[(r["matrix"], r["method"], ival(r, "threads", 1), ival(r, "k"))] = r

    ks_ok: list[int] = []
    gm_spd, gm_rss, gm_km1, gm_dlt = [], [], [], []
    for k in ks_sweep:
        s_list, r_list, k_list, d_list = [], [], [], []
        for m in mats:
            hp = idx.get((m, "HALO-Part", max_t, k))
            mk = idx.get((m, "Mt-KaHyPar-HG", max_t, k))
            if not hp or not mk:
                continue
            ht, mt = fval(hp, "reorder_ms"), fval(mk, "reorder_ms")
            hr, mr = pick_rss_mb(hp), pick_rss_mb(mk)
            hk, mkk = fval(hp, "km1_cut"), fval(mk, "km1_cut")
            hd, md = fval(hp, "delta_hw"), fval(mk, "delta_hw")
            if ht > 0 and mt > 0:
                s_list.append(mt / ht)
            if hr > 0 and mr > 0:
                r_list.append(mr / hr)
            if hk > 0 and mkk > 0:
                k_list.append(mkk / hk)
            if hd > 0 and md > 0:
                d_list.append(hd / md)
        if s_list:
            ks_ok.append(k)
            gm_spd.append(geomean(s_list))
            gm_rss.append(geomean(r_list))
            gm_km1.append(geomean(k_list))
            gm_dlt.append(geomean(d_list))

    if not ks_ok:
        return

    fig, (ax_gm, ax_km) = plt.subplots(1, 2, figsize=(10.6, 3.85))

    # ---- Left panel: 7-matrix geomean ratios vs Mt-KaHyPar-HG (>1 = HALO-Part better) ----
    for ys, color, marker, ls, label in [
        (gm_spd, PALETTE["HALO-Block"], "o", "-", "Speedup (vs. MtK-HG)"),
        (gm_rss, PALETTE["HALO-Part"], "s", "-", "Peak RSS reduction"),
        (gm_km1, PALETTE["Mt-KaHyPar-HG"], "^", "--", "KM1 cut reduction"),
        (gm_dlt, PALETTE["PaToH-Speed"], "D", ":", r"$\delta_{8\times 8}$ gain"),
    ]:
        ax_gm.plot(
            ks_ok, ys, color=color, marker=marker, linestyle=ls,
            markersize=4.3, linewidth=1.45, markerfacecolor="white",
            markeredgewidth=1.15, label=label, zorder=4,
        )

    ax_gm.axhline(1.0, color="#666666", linestyle=":", linewidth=0.95, zorder=2)
    ax_gm.text(ks_ok[0] * 0.85, 0.94, "Parity (1×)", fontsize=9.4, color="#475569", ha="left", va="top")

    ax_gm.set_xscale("log", base=2)
    ax_gm.set_yscale("log")
    xt_left = [k for k in [4, 64, 1024, 16384, 65536] if ks_ok[0] <= k <= ks_ok[-1]]
    ax_gm.set_xlim(ks_ok[0] * 0.65, ks_ok[-1] * 1.55)
    ax_gm.set_xticks(xt_left if xt_left else ks_ok)
    ax_gm.xaxis.set_major_formatter(mticker.FuncFormatter(format_k_ticks))
    ax_gm.xaxis.set_minor_locator(mticker.NullLocator())

    all_gm = [v for v in (gm_spd + gm_rss + gm_km1 + gm_dlt) if math.isfinite(v) and v > 0]
    y_lo = min(0.72, min(all_gm) * 0.80) if all_gm else 0.72
    y_hi = max(all_gm) * 1.25 if all_gm else 8.0
    ax_gm.set_ylim(y_lo, y_hi)
    gm_ticks = [t for t in [0.5, 1, 2, 5, 10] if y_lo * 0.95 <= t <= y_hi * 1.05]
    if gm_ticks:
        ax_gm.set_yticks(gm_ticks)
    ax_gm.yaxis.set_major_formatter(mticker.FuncFormatter(format_mult_x))
    ax_gm.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_gm.set_xlabel("Target partitions $k$")
    ax_gm.set_ylabel("Ratio vs. Mt-KaHyPar HG\n(7-matrix geomean, >1× better)")
    ax_gm.set_title("HALO-Part vs. Mt-KaHyPar HG (7-Matrix Geomean)")
    style_axes(ax_gm, grid_axis="y")
    ax_gm.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.24),
        ncol=2, fontsize=9.6, columnspacing=1.0,
    )

    # ---- Right panel: Per-matrix KM1 ratio (HALO-Part / Mt-KaHyPar-HG, <1 = lower cut) ----
    mat_specs = [
        ("Long_Coup_dt0", "#1f4e79", "o", "-"),
        ("nlpkkt120", "#2e7d5b", "s", "-"),
        ("coPapersCiteseer", "#7a4b8a", "D", "--"),
        ("wb-edu", "#b85c2e", "^", "-"),
        ("ljournal-2008", "#9c2f4f", "v", ":"),
    ]
    plotted_km: list[float] = []
    for mat_name, color, marker, ls in mat_specs:
        if mat_name not in mats:
            continue
        xs, ys = [], []
        for k in ks_sweep:
            hp = idx.get((mat_name, "HALO-Part", max_t, k))
            mk = idx.get((mat_name, "Mt-KaHyPar-HG", max_t, k))
            if not hp or not mk:
                continue
            hk, mkk = fval(hp, "km1_cut"), fval(mk, "km1_cut")
            if hk > 0 and mkk > 0:
                xs.append(k)
                ys.append(hk / mkk)
                plotted_km.append(hk / mkk)
        if xs:
            ax_km.plot(
                xs, ys, color=color, marker=marker, linestyle=ls,
                markersize=4.1, linewidth=1.35, markerfacecolor="white",
                markeredgewidth=1.1, label=mat_name, zorder=4,
            )

    ax_km.axhline(1.0, color="#666666", linestyle=":", linewidth=0.95, zorder=2)
    ax_km.text(ks_ok[-1] * 1.15, 0.92, "Parity (1×)", fontsize=9.4, color="#475569", ha="right", va="top")

    ax_km.set_xscale("log", base=2)
    ax_km.set_yscale("log")
    ax_km.set_xlim(ks_ok[0] * 0.65, ks_ok[-1] * 1.55)
    ax_km.set_xticks(xt_left if xt_left else ks_ok)
    ax_km.xaxis.set_major_formatter(mticker.FuncFormatter(format_k_ticks))
    ax_km.xaxis.set_minor_locator(mticker.NullLocator())

    if plotted_km:
        km_lo = min(0.1, min(plotted_km) * 0.80)
        km_hi = max(1.65, max(plotted_km) * 1.32)
        ax_km.set_ylim(km_lo, km_hi)
        km_ticks = [t for t in [0.1, 0.2, 0.5, 1, 2] if km_lo * 0.9 <= t <= km_hi * 1.05]
        if km_ticks:
            ax_km.set_yticks(km_ticks)
    ax_km.yaxis.set_major_formatter(mticker.FuncFormatter(format_mult_x))
    ax_km.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_km.set_xlabel("Target partitions $k$")
    ax_km.set_ylabel("Relative KM1 vs. MtK-HG\n(lower is better)")
    ax_km.set_title("Connectivity Cut (KM1) Ratio Across $k$")
    style_axes(ax_km, grid_axis="y")
    ax_km.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.24),
        ncol=2, fontsize=9.6, columnspacing=0.9,
    )

    fig.tight_layout(rect=(0, 0.11, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"partitioning_km1_summary.{ext}")
    plt.close(fig)
    print(f"[plot] Saved {out_dir / 'partitioning_km1_summary.{pdf,png}'}")


def fmt_km1_tex(v: float) -> str:
    if not math.isfinite(v) or v <= 0:
        return "--"
    if v >= 1e6:
        return f"{v/1e6:.2f}M"
    if v >= 1e3:
        return f"{v/1e3:.0f}k"
    return f"{v:.0f}"


def tex_escape(s: str) -> str:
    return s.replace("_", r"\_")


def write_latex_tables(rows: list[dict[str, str]], out_path: Path) -> None:
    ek = [r for r in rows if r.get("experiment") == "extreme_k"]
    ss = [r for r in rows if r.get("experiment") == "strong_scaling" and r["status"] == "OK"]
    if not ek:
        return

    mats = sorted(
        set(r["matrix"] for r in ek),
        key=lambda m: max(ival(r, "nnz") for r in ek if r["matrix"] == m),
    )
    max_t = max((ival(r, "threads", 1) for r in ek), default=1)

    lines: list[str] = []
    lines.append("% Auto-generated by scripts/plot_extreme_k.py — requires \\usepackage{booktabs}")
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(r"\setlength{\tabcolsep}{4.5pt}")
    lines.append(
        r"\caption{Extreme-$k$ scalability and $8{\times}8$ block density ($\delta_{8\times 8}$) across large "
        r"SuiteSparse matrices (deterministically scrambled; $600\,$s timeout). For each partitioner we report "
        r"its best feasible $k \le \lceil N/8\rceil$ (highest $\delta_{8\times 8}$ before TLE).}"
    )
    lines.append(r"\label{tab:extreme_k}")
    lines.append(r"\begin{tabular}{@{}lrr|rrr|rrr|rrr|rr@{}}")
    lines.append(r"\toprule")
    lines.append(
        r"& & & \multicolumn{3}{c|}{\textbf{HALO-Block (64T)}} & "
        r"\multicolumn{3}{c|}{\textbf{Mt-KaHyPar HG (64T)}} & "
        r"\multicolumn{3}{c|}{\textbf{PaToH Speed (1T)}} & "
        r"\multicolumn{2}{c@{}}{\textbf{HALO vs.\ MtK-HG}} \\"
    )
    lines.append(
        r"Matrix & $N$ & nnz & Time & RSS & $\delta_{8\times 8}$ & "
        r"Time ($k^\star$) & RSS & $\delta_{8\times 8}$ & "
        r"Time ($k^\star$) & RSS & $\delta_{8\times 8}$ & "
        r"Speedup & RSS$\downarrow$ \\"
    )
    lines.append(r"\midrule")

    spds_mk, rsss_mk, dr_mk = [], [], []
    spds_pa, rsss_pa, dr_pa = [], [], []

    for m in mats:
        mr = [r for r in ek if r["matrix"] == m]
        N = ival(mr[0], "rows")
        nnz = ival(mr[0], "nnz")
        n_str = f"{N/1e6:.2f}M" if N >= 1e6 else f"{N/1e3:.0f}k"
        nnz_str = f"{nnz/1e6:.1f}M"

        hb_l = [r for r in mr if r["method"] == "HALO-Block" and ival(r, "threads", 1) == max_t and r["status"] == "OK"]
        if not hb_l:
            continue
        hb = hb_l[0]
        hb_s = fval(hb, "reorder_ms") / 1000.0
        hb_gb = pick_rss_mb(hb) / 1024.0
        hb_d = fval(hb, "delta_hw")

        def fmt_part(meth: str, tp: int):
            sub = [r for r in mr if r["method"] == meth and ival(r, "threads", 1) == tp]
            ok = [r for r in sub if r["status"] == "OK"]
            has_tle = any(r["status"] == "TLE" for r in sub)
            if not ok:
                return r"\textsc{tle}", "--", "--", None
            best = max(ok, key=lambda r: fval(r, "delta_hw", -1))
            bs = fval(best, "reorder_ms") / 1000.0
            bgb = pick_rss_mb(best) / 1024.0
            bd = fval(best, "delta_hw")
            kl = best["k_label"]
            kl_tex = r"$N/8$" if kl == "N/8" else format_k_ticks(float(kl), 0)
            dag = r"$^\dagger$" if has_tle else ""
            return f"{bs:.1f}s ({kl_tex}){dag}", f"{bgb:.1f}G", f"{bd:.4f}", (bs, bgb, bd)

        mk_t, mk_r, mk_d, mk_v = fmt_part("Mt-KaHyPar-HG", max_t)
        pa_t, pa_r, pa_d, pa_v = fmt_part("PaToH-Speed", 1)

        spd_s, rss_s = "--", "--"
        if mk_v is not None:
            spd = mk_v[0] / hb_s
            rss_r = mk_v[1] / max(hb_gb, 1e-6)
            spds_mk.append(spd)
            rsss_mk.append(rss_r)
            dr_mk.append(hb_d / max(mk_v[2], 1e-9))
            spd_s = f"\\textbf{{{spd:.1f}$\\times$}}"
            rss_s = f"{rss_r:.1f}$\\times$"
        if pa_v is not None:
            spds_pa.append(pa_v[0] / hb_s)
            rsss_pa.append(pa_v[1] / max(hb_gb, 1e-6))
            dr_pa.append(hb_d / max(pa_v[2], 1e-9))

        hb_d_tex = f"\\textbf{{{hb_d:.4f}}}" if (mk_v is None or hb_d >= mk_v[2]) else f"{hb_d:.4f}"
        lines.append(
            f"{tex_escape(m)} & {n_str} & {nnz_str} & "
            f"{hb_s:.2f}s & {hb_gb:.2f}G & {hb_d_tex} & "
            f"{mk_t} & {mk_r} & {mk_d} & "
            f"{pa_t} & {pa_r} & {pa_d} & "
            f"{spd_s} & {rss_s} \\\\"
        )

    lines.append(r"\midrule")
    lines.append(
        f"\\textbf{{Geomean}} & -- & -- & -- & -- & \\textbf{{{geomean(dr_mk):.2f}$\\times$ vs.\\ MtK}} & "
        f"-- & -- & -- & -- & -- & -- & "
        f"\\textbf{{{geomean(spds_mk):.1f}$\\times$}} & \\textbf{{{geomean(rsss_mk):.1f}$\\times$}} \\\\"
    )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(
        r"\vspace{2pt}\\\footnotesize{$^\dagger$Method hit the $600\,$s TLE at larger $k$ "
        r"(including $k=N/8$); best completed $k^\star$ is shown.}"
    )
    lines.append(r"\end{table*}")

    # ---- Table 2: Strong Scaling Summary ----
    if ss:
        lines.append("")
        lines.append(r"\begin{table}[t]")
        lines.append(r"\centering")
        lines.append(r"\small")
        lines.append(r"\setlength{\tabcolsep}{4pt}")
        lines.append(
            r"\caption{Strong scaling of \textsc{HALO-Block} ($T=1 \to 64$ threads): wall-clock latency, "
            r"peak throughput (Mnnz/s), and per-stage time at peak $T$.}"
        )
        lines.append(r"\label{tab:strong_scaling}")
        lines.append(r"\begin{tabular}{@{}lrrrrrrr@{}}")
        lines.append(r"\toprule")
        lines.append(
            r"Matrix & $T{=}1$ & Best $T$ & Speedup & Peak Mnnz/s & Sketch & Wave & Pack \\"
        )
        lines.append(r"\midrule")
        spds_ss = []
        for m in mats:
            hb = sorted(
                [r for r in ss if r["matrix"] == m and r["method"] == "HALO-Block"],
                key=lambda r: ival(r, "threads", 1),
            )
            if not hb:
                continue
            r1 = hb[0]
            rb = min(hb, key=lambda r: fval(r, "reorder_ms"))
            t1 = fval(r1, "reorder_ms")
            tb = fval(rb, "reorder_ms")
            spd = t1 / max(tb, 1e-6)
            spds_ss.append(spd)
            lines.append(
                f"{tex_escape(m)} & {t1/1000:.2f}s & {tb/1000:.2f}s ({ival(rb,'threads')}T) & "
                f"{spd:.2f}$\\times$ & {fval(rb,'throughput_mnnz_s'):.0f} & "
                f"{fval(rb,'sketch_ms'):.0f}ms & {fval(rb,'wave_ms'):.0f}ms & {fval(rb,'pack_ms'):.0f}ms \\\\"
            )
        lines.append(r"\midrule")
        lines.append(
            f"\\textbf{{Geomean}} & -- & -- & \\textbf{{{geomean(spds_ss):.2f}$\\times$}} & -- & -- & -- & -- \\\\"
        )
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table}")

    # ---- Table 3: HALO-Part v2 vs Mt-KaHyPar-HG Summary (k=64 and k=1024, 64T) ----
    idx_hp = {(r["matrix"], r["method"], ival(r, "threads", 1), ival(r, "k")): r for r in ek}
    part_ks = [64, 1024]
    if any((m, "HALO-Part", max_t, k) in idx_hp and (m, "Mt-KaHyPar-HG", max_t, k) in idx_hp
           for m in mats for k in part_ks):
        lines.append("")
        lines.append(r"\begin{table*}[t]")
        lines.append(r"\centering")
        lines.append(r"\small")
        lines.append(r"\setlength{\tabcolsep}{4.0pt}")
        lines.append(
            r"\caption{\textsc{HALO-Part} ($64\,$T, 3-rep median with intra-partition leaf packing) vs.\ "
            r"\textsc{Mt-KaHyPar HG} ($64\,$T, \textsc{large\_k}/KM1) at $k\in\{64,1024\}$ across all 7 SuiteSparse matrices.}"
        )
        lines.append(r"\label{tab:halo_part_summary}")
        lines.append(r"\begin{tabular}{@{}lr|rrrrr|rrrrr@{}}")
        lines.append(r"\toprule")
        lines.append(
            r"& & \multicolumn{5}{c|}{\textbf{HALO-Part (64T)}} & "
            r"\multicolumn{5}{c@{}}{\textbf{Mt-KaHyPar HG (64T)}} \\"
        )
        lines.append(
            r"Matrix & $k$ & Time & RSS & KM1 & EdgeCut & $\delta_{8\times 8}$ & "
            r"Time & RSS & KM1 & EdgeCut & $\delta_{8\times 8}$ \\"
        )
        lines.append(r"\midrule")

        gm_spd, gm_rss, gm_km1, gm_ec, gm_dlt = [], [], [], [], []
        for m in mats:
            for ki, k_val in enumerate(part_ks):
                hp = idx_hp.get((m, "HALO-Part", max_t, k_val))
                mk = idx_hp.get((m, "Mt-KaHyPar-HG", max_t, k_val))
                if not hp or not mk:
                    continue
                ht, mt = fval(hp, "reorder_ms") / 1000.0, fval(mk, "reorder_ms") / 1000.0
                hr, mr = pick_rss_mb(hp) / 1024.0, pick_rss_mb(mk) / 1024.0
                hk, mkk = fval(hp, "km1_cut"), fval(mk, "km1_cut")
                he, me = fval(hp, "edge_cut_ratio"), fval(mk, "edge_cut_ratio")
                hd, md = fval(hp, "delta_hw"), fval(mk, "delta_hw")

                if ht > 0 and mt > 0:
                    gm_spd.append(mt / ht)
                if hr > 0 and mr > 0:
                    gm_rss.append(mr / hr)
                if hk > 0 and mkk > 0:
                    gm_km1.append(mkk / hk)
                if he > 0 and me > 0:
                    gm_ec.append(me / he)
                if hd > 0 and md > 0:
                    gm_dlt.append(hd / md)

                ht_s = f"\\textbf{{{ht:.2f}s}}" if ht < mt else f"{ht:.2f}s"
                mt_s = f"\\textbf{{{mt:.2f}s}}" if mt < ht else f"{mt:.2f}s"
                hr_s = f"\\textbf{{{hr:.2f}G}}" if hr < mr else f"{hr:.2f}G"
                mr_s = f"{mr:.2f}G"
                hk_s = f"\\textbf{{{fmt_km1_tex(hk)}}}" if hk < mkk else fmt_km1_tex(hk)
                mk_s = f"\\textbf{{{fmt_km1_tex(mkk)}}}" if mkk < hk else fmt_km1_tex(mkk)
                he_s = f"\\textbf{{{he:.3f}}}" if he < me - 0.0005 else f"{he:.3f}"
                me_s = f"\\textbf{{{me:.3f}}}" if me < he - 0.0005 else f"{me:.3f}"
                hd_s = f"\\textbf{{{hd:.4f}}}" if hd > md + 0.00005 else f"{hd:.4f}"
                md_s = f"\\textbf{{{md:.4f}}}" if md > hd + 0.00005 else f"{md:.4f}"

                m_col = tex_escape(m) if ki == 0 else ""
                lines.append(
                    f"{m_col} & {k_val} & "
                    f"{ht_s} & {hr_s} & {hk_s} & {he_s} & {hd_s} & "
                    f"{mt_s} & {mr_s} & {mk_s} & {me_s} & {md_s} \\\\"
                )
            lines.append(r"\addlinespace[2pt]")

        lines.append(r"\midrule")
        lines.append(
            f"\\textbf{{Geomean ratio}} & \\textbf{{vs.\\ MtK}} & "
            f"\\textbf{{{geomean(gm_spd):.2f}$\\times$}} & "
            f"\\textbf{{{geomean(gm_rss):.2f}$\\times$}} & "
            f"\\textbf{{{geomean(gm_km1):.2f}$\\times$}} & "
            f"\\textbf{{{geomean(gm_ec):.2f}$\\times$}} & "
            f"\\textbf{{{geomean(gm_dlt):.2f}$\\times$}} & "
            r"\multicolumn{5}{c@{}}{(factor $>1\times$ favors \textsc{HALO-Part})} \\"
        )
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"\end{table*}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[tex] Saved {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Tufte Extreme-k & Strong-Scaling plots and LaTeX tables")
    ap.add_argument(
        "--csv",
        nargs="+",
        default=[str(ROOT / "results" / "extreme_k_scaling.csv")],
        help="Input CSV file(s), glob(s), or directory of per-matrix CSVs",
    )
    ap.add_argument("--out-dir", default=str(ROOT / "plots" / "extreme_k"), help="Output directory")
    ap.add_argument("--timeout", type=float, default=600.0, help="Timeout ceiling (s) for TLE markers")
    ap.add_argument(
        "--main-matrices",
        nargs="+",
        default=None,
        help="Optional 4 matrices for main-paper breakdown figure (rest go to appendix figure)",
    )
    ap.add_argument("--rss-matrix", default=None, help="Matrix to showcase in Peak RSS vs. k panel")
    ap.add_argument("--scale-matrix", default=None, help="Matrix to showcase in Strong Scaling panel")
    args = ap.parse_args()

    rows = load_rows(args.csv)
    if not rows:
        print("No rows loaded from input CSV(s).", flush=True)
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_tufte_rc()

    plot_extreme_k_breakdown(rows, out_dir, args.timeout, args.main_matrices)
    plot_memory_and_pareto(rows, out_dir, args.rss_matrix)
    plot_strong_scaling(rows, out_dir, args.scale_matrix)
    plot_partitioning_summary(rows, out_dir)
    write_latex_tables(rows, out_dir / "extreme_k_tables.tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
