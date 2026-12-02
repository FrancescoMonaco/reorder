#!/usr/bin/env python3
"""Sequentially (re)extract fingerprints for every matrix in a list file.
One micromamba invocation (no per-matrix startup cost), progress every 25.
Defaults reproduce the original SuiteSparse run; --list points it at any list.
Usage (reorder_env):
    micromamba run -n reorder_env python scripts/extract_all.py [OUTDIR] [--list LIST]
    # e.g. SPRINkLE AI matrices:
    micromamba run -n reorder_env python scripts/extract_all.py \
        /data/matrices/features_ai --list /data/matrices/datasets/ai_matrices.txt
"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from matrix_features import extract, write_row, COLS
ap = argparse.ArgumentParser(description="Extract matrix fingerprints for every matrix in a list.")
ap.add_argument("outdir", nargs="?", default="/data/matrices/features",
                help="output dir for per-matrix CSVs (default: /data/matrices/features)")
ap.add_argument("--list", default="/data/matrices/datasets/matrices_extended.txt",
                help="list of .mtx paths, one per line (default: matrices_extended.txt)")
ap.add_argument("--with-betweenness", dest="with_betweenness", action="store_true", default=True,
                help="compute sampled betweenness centrality (default: on; capped by --max-nodes-betweenness)")
ap.add_argument("--no-betweenness", dest="with_betweenness", action="store_false",
                help="skip betweenness centrality (faster)")
ap.add_argument("--max-nodes-betweenness", type=int, default=500_000,
                help="skip betweenness when the structural graph exceeds this many nodes")
ap.add_argument("--max-nodes-spectral", type=int, default=1_000_000,
                help="skip spectral eigenvalues when the largest component exceeds this many nodes")
ap.add_argument("--max-betweenness-sources", type=int, default=128,
                help="number of sampled sources for mean betweenness (accuracy/speed knob)")
a = ap.parse_args()
lst = Path(a.list)
outdir = Path(a.outdir)
outdir.mkdir(parents=True, exist_ok=True)
paths = [l.strip() for l in open(lst) if l.strip()]
ok = err = 0; t0 = time.perf_counter(); last_s = "?"
for i, p in enumerate(paths):
    mp = Path(p); out = outdir/(mp.stem+".csv")
    try:
        rec = extract(mp, with_betweenness=a.with_betweenness,
                      max_nodes_betweenness=a.max_nodes_betweenness,
                      max_nodes_spectral=a.max_nodes_spectral,
                      max_betweenness_sources=a.max_betweenness_sources)
        write_row(rec, out); ok += 1; last_s = str(rec.get("feat_s", "?"))+"s"
    except Exception as e:
        rec = {"matrix": mp.name, "status": f"error: {type(e).__name__}: {e}"}
        for c in COLS:
            rec.setdefault(c, "")
        write_row(rec, out); err += 1; last_s = "ERR"
    if (i+1) % 25 == 0 or (i+1) == len(paths):
        print(f"[{i+1}/{len(paths)}] ok={ok} err={err} elapsed={time.perf_counter()-t0:.0f}s last={mp.stem} {last_s}", flush=True)
print(f"DONE ok={ok} err={err} total={time.perf_counter()-t0:.1f}s")

