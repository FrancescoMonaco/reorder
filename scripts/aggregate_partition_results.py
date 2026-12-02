#!/usr/bin/env python3
"""Aggregate ANALYSIS_PARTITION SbatchMan results into a CSV table."""
import argparse
import csv
import json
from pathlib import Path

try:
    import yaml
except ImportError:
    raise SystemExit("PyYAML is required")

ROOT = Path(__file__).resolve().parents[1]
EXP_ROOT = ROOT / "SbatchMan" / "experiments"

FIELDS = [
    "matrix", "perm", "k", "job_id",
    "nnz", "edge_cut", "edge_cut_ratio", "internal_nnz",
    "max_row_block_nnz", "avg_row_block_nnz", "imbalance",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-root", default=str(EXP_ROOT))
    ap.add_argument("--out", default=str(ROOT / "results" / "results_partition.csv"))
    args = ap.parse_args()

    rows = {}
    n = 0
    for meta_path in Path(args.exp_root).rglob("ANALYSIS_PARTITION/*/metadata.yaml"):
        exp_dir = meta_path.parent
        stdout_path = exp_dir / "stdout.log"
        if not stdout_path.exists():
            continue
        try:
            meta = yaml.safe_load(meta_path.read_text())
        except Exception:
            continue
        if not isinstance(meta, dict):
            continue
        if meta.get("status") not in (None, "COMPLETED"):
            if meta.get("status") != "COMPLETED":
                continue
        vars_ = meta.get("variables") or {}
        mtx = vars_.get("mtx")
        perm = vars_.get("perm")
        k = vars_.get("k")
        job_id = meta.get("job_id")
        try:
            data = json.loads(stdout_path.read_text().strip().splitlines()[0])
        except Exception:
            continue
        matrix = data.get("matrix") or (Path(mtx).name if mtx else "")
        algo = perm or data.get("perm_type") or "unknown"
        if isinstance(algo, str) and "/" in algo:
            algo = Path(algo).name
        k = k if k is not None else data.get("k")
        key = (matrix, algo, int(k) if k is not None else None)
        row = {
            "matrix": matrix,
            "perm": algo,
            "k": int(k) if k is not None else data.get("k"),
            "job_id": job_id,
            "nnz": data.get("nnz"),
            "edge_cut": data.get("edge_cut"),
            "edge_cut_ratio": data.get("edge_cut_ratio"),
            "internal_nnz": data.get("internal_nnz"),
            "max_row_block_nnz": data.get("max_row_block_nnz"),
            "avg_row_block_nnz": data.get("avg_row_block_nnz"),
            "imbalance": data.get("imbalance"),
        }
        prev = rows.get(key)
        if prev is None or (job_id or 0) >= (prev.get("job_id") or 0):
            rows[key] = row
        n += 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in sorted(rows.values(), key=lambda x: (x["matrix"], x["perm"], x["k"])):
            w.writerow(r)
    print(f"Parsed {n} stdout files -> {len(rows)} unique rows -> {out}")


if __name__ == "__main__":
    main()
