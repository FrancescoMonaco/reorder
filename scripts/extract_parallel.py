#!/usr/bin/env python3
"""Parallel fingerprint extraction: split a matrix list across N worker
processes, each writing to the same output dir (one CSV per matrix, so no
write contention). Resumable: matrices whose CSV already exists are skipped.

Usage (reorder_env):
    micromamba run -n reorder_env python scripts/extract_parallel.py OUTDIR \
        --list LIST --workers 16
"""
import argparse, sys, time, os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.path.insert(0, str(Path(__file__).parent))
from matrix_features import extract, write_row


def work(args):
    mp, out, kw = args
    try:
        rec = extract(Path(mp), **kw)
        write_row(rec, out)
        return (mp, rec.get("status", "?"), rec.get("feat_s", "?"))
    except Exception as e:
        rec = {"matrix": Path(mp).name, "status": f"error: {type(e).__name__}: {e}"}
        try:
            write_row(rec, out)
        except Exception:
            pass
        return (mp, rec["status"], "ERR")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--list", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--resume", action="store_true", default=True,
                    help="skip matrices whose CSV already exists (default: on)")
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--with-betweenness", dest="with_betweenness",
                    action="store_true", default=True)
    ap.add_argument("--no-betweenness", dest="with_betweenness", action="store_false")
    ap.add_argument("--max-nodes-betweenness", type=int, default=500_000)
    ap.add_argument("--max-nodes-spectral", type=int, default=1_000_000)
    ap.add_argument("--max-betweenness-sources", type=int, default=128)
    a = ap.parse_args()

    lst = Path(a.list); outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)
    paths = [l.strip() for l in open(lst) if l.strip()]
    kw = dict(with_betweenness=a.with_betweenness,
              max_nodes_betweenness=a.max_nodes_betweenness,
              max_nodes_spectral=a.max_nodes_spectral,
              max_betweenness_sources=a.max_betweenness_sources)
    tasks = []
    skipped = 0
    for p in paths:
        out = outdir / (Path(p).stem + ".csv")
        if a.resume and out.exists():
            skipped += 1
            continue
        tasks.append((p, out, kw))
    print(f"total={len(paths)} todo={len(tasks)} skipped(resume)={skipped} "
          f"workers={a.workers}", flush=True)
    t0 = time.perf_counter(); done = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(work, t): t for t in tasks}
        for fu in as_completed(futs):
            mp, status, fs = fu.result()
            done += 1
            if done % 20 == 0 or done == len(tasks):
                print(f"[{done}/{len(tasks)}] {time.perf_counter()-t0:.0f}s "
                      f"last={Path(mp).stem} {status} {fs}s", flush=True)
    print(f"DONE {done} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
