"""
Missing Experiments Report + targeted experiment relaunch

Walk through the experiment pipeline and show what's missing at each stage:

1. Analysis: the base set of matrices that have been analyzed.
2. Filtered: matrices that survive filter_config.yaml filters.
3. Operations: for each kernel (algo), which filtered matrices are missing
   — overall and per reordering.

When one or more of ``--perms`` / ``--analysis`` / ``--operations`` is given,
the script computes the missing experiments for the corresponding SbatchMan
YAML file(s) and relaunches only those (via ``sbatchman launch``) instead of
re-launching the whole batch.  Completed jobs are never re-submitted: the
narrowed YAML contains only the missing matrix/permutation combinations, and
by default any not-archived ``FAILED`` jobs for the involved ``(config, tag)``
are deleted first so they are genuinely re-run (pass ``--force`` to skip the
pre-delete and force re-submission).

The original way to send the experiments is via the YAMLs under
``yamls/`` (``sbatchman launch -f yamls/...``); this script narrows those
YAMLs down to the missing matrices and forwards them to sbatchman.
"""

import argparse
import copy
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import pandas as pd
import yaml

from plot_utils import load_filter_config, apply_filters
from settings import KERNEL_NAMES, get_perm_display

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_PERMS_DIR = "/data/matrices/perms"

# SbatchMan API (only required for the relaunch functionality).
try:
    from sbatchman.config.global_config import get_cluster_name
    from sbatchman.core.jobs_manager import delete_jobs
    from sbatchman.core.launcher import launch_jobs_from_file
    from sbatchman.core.status import Status
    _SBATCHMAN_AVAILABLE = True
except Exception:  # pragma: no cover - environment without sbatchman
    _SBATCHMAN_AVAILABLE = False


# ── helpers ─────────────────────────────────────────────────────────────────

def _kernel_id(algo: str, block_size) -> str:
    """Strip reordering suffixes from algo to get the kernel identity."""
    algo = re.sub(r'_(NO_REORDER|ROW|SYMMETRIC|ASYMMETRIC)', '', algo)
    if pd.notna(block_size) and block_size > 0:
        return f"{algo}_bs{int(block_size)}"
    return algo


def _display_kernel(kid: str) -> str:
    return KERNEL_NAMES.get(kid, kid)


def _display_perm(perm: str) -> str:
    if perm == 'None':
        return 'None (original)'
    return get_perm_display(perm)


# ── YAML / list-file helpers ────────────────────────────────────────────────

def _resolve_path(path_or_ref: str) -> Path:
    """Resolve a path that may be relative to the repository root."""
    p = Path(path_or_ref)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p


def _load_yaml(path: Path):
    with open(path) as f:
        return yaml.safe_load(f)


def _dump_yaml(obj, path: Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(obj, f, sort_keys=False, default_flow_style=False)


def _read_matrix_list(path: Path):
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def _write_matrix_list(paths, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for p in paths:
            f.write(p + "\n")


# ── missing-experiment computation ─────────────────────────────────────────

def _missing_operations(df_op, filtered, tag, perms, ncols):
    """List of (matrix, perm, n_cols) missing for operations algo == tag."""
    sub = df_op[df_op["algo"] == tag] if "algo" in df_op.columns else df_op.iloc[0:0]
    out = []
    for perm in perms:
        for n in ncols:
            present = set(sub[(sub["perm"] == perm) & (sub["n_cols"] == n)]
                          ["matrix"].astype(str))
            for m in sorted(filtered - present):
                out.append((m, perm, int(n)))
    return out


def _missing_analysis(df_an, filtered, perms):
    """List of (matrix, perm) missing for analysis."""
    out = []
    for perm in perms:
        present = set(df_an[df_an["perm"] == perm]["matrix"].astype(str))
        for m in sorted(filtered - present):
            out.append((m, perm))
    return out


def _missing_perms(perms_dir, tag, target_names):
    """Matrix names (from target_names) lacking a <tag>/<name>.perm file."""
    out = []
    for m in sorted(target_names):
        perm_path = Path(perms_dir) / tag / (Path(m).stem + ".perm")
        if not perm_path.exists():
            out.append(m)
    return out


# ── YAML narrowing ─────────────────────────────────────────────────────────

def _narrow_yaml_for_tag(base, config, job, by_suite, variables_keep, tmpdir: Path):
    """Return a narrowed YAML path that only launches *job* for the missing
    matrices grouped by suite in *by_suite* (suite -> [matrix paths]).
    Returns None if there is nothing to launch."""
    if not by_suite:
        return None

    y = copy.deepcopy(base)
    y["variables"] = copy.deepcopy(base.get("variables", {}))

    mtx_map = {}
    for suite, paths in by_suite.items():
        if not paths:
            continue
        lst = tmpdir / f"mtx_{suite}.txt"
        _write_matrix_list(paths, lst)
        mtx_map[suite] = str(lst)
    if not mtx_map:
        return None

    y["variables"]["suite"] = list(mtx_map.keys())
    y["variables"]["mtx"] = {"map": mtx_map}
    for key, vals in variables_keep.items():
        if key in y["variables"] and vals:
            y["variables"][key] = vals

    # Keep only this config + tag.
    new_jobs = []
    for j in y.get("jobs", []):
        if j.get("config") != config:
            continue
        cjs = [cj for cj in j.get("config_jobs", []) if cj.get("tag") == job.get("tag")]
        if cjs:
            new_jobs.append({"config": config, "config_jobs": cjs})
    y["jobs"] = new_jobs

    if "preprocess" in base:
        y["preprocess"] = base["preprocess"]

    out = tmpdir / f"narrowed_{config}_{job['tag']}.yaml"
    _dump_yaml(y, out)
    return out


# ── relaunch ───────────────────────────────────────────────────────────────

def _relaunch(args, df_op, df_an, filtered_matrices):
    if not _SBATCHMAN_AVAILABLE:
        print("Error: --perms/--analysis/--operations require 'sbatchman' "
              "importable (run inside reorder_env).", file=sys.stderr)
        sys.exit(1)
    try:
        cluster_name = get_cluster_name()
    except Exception as e:
        print(f"Error: SbatchMan cluster name is not set ({e}). "
              "Run 'sbatchman set-cluster-name <name>' first.", file=sys.stderr)
        sys.exit(1)

    requested = [r for r in (args.perms, args.analysis, args.operations) if r]
    yaml_bases, list_files = [], []
    for rel in requested:
        ypath = _resolve_path(rel)
        if not ypath.exists():
            print(f"Error: YAML file not found: {ypath}", file=sys.stderr)
            sys.exit(1)
        base = _load_yaml(ypath)
        yaml_bases.append((rel, base))
        list_files.extend(base.get("variables", {}).get("mtx", {}).get("map", {}).values())

    name_to_path = {}
    for lf in list_files:
        for p in _read_matrix_list(Path(lf)):
            name_to_path[Path(p).name] = p

    target_names = set(filtered_matrices)
    tmpdir = Path(tempfile.mkdtemp(prefix="missing_experiments_"))
    launched_total = 0

    for rel, base in yaml_bases:
        is_operations = "operations" in Path(rel).name.lower()
        is_analysis = "analysis" in Path(rel).name.lower()
        variables = base.get("variables", {}) or {}
        perms = variables.get("perm", [])
        ncols = variables.get("n_cols", [])

        for j in base.get("jobs", []) or []:
            config = j.get("config")
            for cj in j.get("config_jobs", []) or []:
                tag = cj.get("tag")
                if tag is None:
                    continue
                if is_operations:
                    missing_tuples = _missing_operations(df_op, filtered_matrices,
                                                         tag, perms, ncols)
                    missing_names = [m for (m, _, _) in missing_tuples]
                    variables_keep = {}
                    if "perm" in variables:
                        variables_keep["perm"] = sorted({p for (_, p, _) in missing_tuples})
                    if "n_cols" in variables:
                        variables_keep["n_cols"] = sorted({int(n) for (_, _, n) in missing_tuples})
                elif is_analysis:
                    missing_tuples = _missing_analysis(df_an, filtered_matrices, perms)
                    missing_names = [m for (m, _) in missing_tuples]
                    variables_keep = {}
                    if "perm" in variables:
                        variables_keep["perm"] = sorted({p for (_, p) in missing_tuples})
                else:
                    missing_names = _missing_perms(DEFAULT_PERMS_DIR, tag, target_names)
                    variables_keep = {}
                if not missing_names:
                    continue
                by_suite = defaultdict(list)
                for m in missing_names:
                    path = name_to_path.get(m)
                    if path is None:
                        print(f"  [warning] matrix '{m}' not in any suite list; skipping",
                              file=sys.stderr)
                        continue
                    suite = next((Path(lf).stem for lf in list_files
                                  if Path(path) in [Path(x) for x in _read_matrix_list(Path(lf))]),
                                 None)
                    if suite is None:
                        continue
                    by_suite[suite].append(path)
                narrowed = _narrow_yaml_for_tag(base, config, cj, by_suite,
                                                variables_keep, tmpdir)
                if narrowed is None:
                    continue
                print(f"\nRelaunching {tag} ({config}) from {rel}: "
                      f"{len(missing_names)} missing matrix(s)")
                if not args.dry_run and not args.force:
                    try:
                        delete_jobs(cluster_name=cluster_name, config_name=config,
                                    tag=tag, status=[Status.FAILED],
                                    not_archived=True)
                    except Exception as e:
                        print(f"  [warning] could not delete failed jobs for {tag}: {e}",
                              file=sys.stderr)
                try:
                    launched = launch_jobs_from_file(narrowed, force=args.force,
                                                     dry_run=args.dry_run,
                                                     ignore_archived=True)
                    n_ok = len([x for x in launched
                                if getattr(x, "status", "") != "FAILED_SUBMISSION"])
                    verb = "would launch" if args.dry_run else "launched"
                    print(f"  -> {verb} {n_ok} job(s)")
                    launched_total += n_ok
                except Exception as e:
                    print(f"  [error] sbatchman launch failed for {tag}: {e}",
                          file=sys.stderr)
    print(f"\nTotal jobs {'to be ' if args.dry_run else ''}launched: {launched_total}")


# ── main ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--filter-config', default=None,
                    help='Path to filter_config.yaml')
    ap.add_argument('--no-filter', action='store_true',
                    help='Skip filtering (use all matrices)')
    ap.add_argument('-v', '--verbose', action='store_true',
                    help='List individual missing matrices')
    ap.add_argument('--perms', default=None,
                    help='Relaunch missing/failed permutation jobs from this YAML')
    ap.add_argument('--analysis', default=None,
                    help='Relaunch missing/failed analysis jobs from this YAML')
    ap.add_argument('--operations', default=None,
                    help='Relaunch missing/failed operations jobs from this YAML')
    ap.add_argument('--dry-run', action='store_true',
                    help='Show what would be launched without submitting')
    ap.add_argument('--force', action='store_true',
                    help='Force re-submission without pre-deleting FAILED jobs')
    args = ap.parse_args()

    # ── load config & paths ─────────────────────────────────────────────
    cfg = load_filter_config(args.filter_config)
    data = cfg.get('data', {})
    ops_csv = data.get('operations_csv', 'results/results_operations.csv')
    ana_csv = data.get('analysis_csv', 'results/results_analysis.csv')
    mat_list = data.get('matrices_list', 'datasets/matrices_list_mtx.txt')

    # ── load CSVs ───────────────────────────────────────────────────────
    try:
        df_op = pd.read_csv(ops_csv)
        df_an = pd.read_csv(ana_csv)
    except Exception as e:
        print(f"Error reading CSVs: {e}", file=sys.stderr)
        sys.exit(1)

    for df in (df_op, df_an):
        df['matrix'] = df['matrix'].astype(str)
        df['perm'] = df['perm'].fillna('None').astype(str)
        df['perm_type'] = df['perm_type'].fillna('UNKNOWN').astype(str)

    # ── Stage 1: Analysis (base set) ───────────────────────────────────
    analysis_matrices = sorted(df_an['matrix'].unique())
    print('=' * 65)
    print('STAGE 1 — Analysis (base set of matrices)')
    print('=' * 65)
    print(f'  Matrices with analysis data: {len(analysis_matrices)}')

    # ── Stage 2: After filters ─────────────────────────────────────────
    if args.no_filter:
        filtered_matrices = set(analysis_matrices)
        print('\n  (filtering skipped)')
    else:
        filt = cfg.get('filters', {})
        _, df_an_f = apply_filters(
            df_op, df_an,
            matrices_list_path=mat_list,
            one_per_family=filt.get('one_per_family', True),
            square_only=filt.get('square_only', True),
            min_size=filt.get('min_size'),
            max_size=filt.get('max_size'),
            min_bandwidth=filt.get('min_bandwidth'),
            max_sparsity_factor=filt.get('max_sparsity_factor'),
            filter_diagonal=filt.get('filter_diagonal', True),
        )
        filtered_matrices = set(df_an_f['matrix'].unique())

    dropped = set(analysis_matrices) - filtered_matrices
    print(f'\n  Matrices after filtering: {len(filtered_matrices)}')
    print(f'  Dropped by filters:      {len(dropped)}')

    print('\n' + '=' * 65)
    print('STAGE 2 — These are the matrices we care about')
    print('=' * 65)
    print(f'  Target matrix count: {len(filtered_matrices)}')

    # ── Stage 3: Operations coverage ───────────────────────────────────
    # restrict operations to only the filtered matrices
    df_op_f = df_op[df_op['matrix'].isin(filtered_matrices)].copy()

    # derive kernel_id
    if 'algo' in df_op_f.columns:
        df_op_f['kernel_id'] = df_op_f.apply(
            lambda r: _kernel_id(r['algo'], r.get('block_size')), axis=1)
    else:
        df_op_f['kernel_id'] = 'UNKNOWN'

    kernels = sorted(df_op_f['kernel_id'].unique())

    # all (perm, perm_type) combos seen across data
    all_reorderings = sorted(
        df_op_f[['perm', 'perm_type']].drop_duplicates().itertuples(index=False, name=None))

    print('\n' + '=' * 65)
    print('STAGE 3 — Operations: missing matrices per kernel')
    print('=' * 65)
    print(f'  Kernels found:      {len(kernels)}')
    print(f'  Reorderings found:  {len(all_reorderings)}')
    print(f'  n_cols values:      '
          f'{sorted(df_op_f["n_cols"].dropna().unique().astype(int)) if "n_cols" in df_op_f.columns else "N/A"}')

    # Include n_cols in the grouping if present
    has_ncols = 'n_cols' in df_op_f.columns
    if has_ncols:
        ncols_values = sorted(df_op_f['n_cols'].dropna().unique().astype(int))
    else:
        ncols_values = [None]

    for n_cols in ncols_values:
        if has_ncols and len(ncols_values) > 1:
            print(f'\n  ── n_cols = {n_cols} ──')

        if has_ncols and n_cols is not None:
            df_slice = df_op_f[df_op_f['n_cols'] == n_cols]
        else:
            df_slice = df_op_f

        for kid in kernels:
            df_k = df_slice[df_slice['kernel_id'] == kid]
            present = set(df_k['matrix'].unique())
            missing_any = filtered_matrices - present

            display = _display_kernel(kid)
            print(f'\n  Kernel: {display} ({kid})')
            print(f'    Present: {len(present)} / {len(filtered_matrices)}'
                  f'   Missing (any reordering): {len(missing_any)}')

            if args.verbose and missing_any:
                for m in sorted(missing_any):
                    print(f'      - {m}')

            # per-reordering breakdown
            for perm, perm_type in all_reorderings:
                df_kr = df_k[(df_k['perm'] == perm) & (df_k['perm_type'] == perm_type)]
                present_r = set(df_kr['matrix'].unique())
                missing_r = filtered_matrices - present_r
                label = _display_perm(perm)
                print(f'    {label:>20s} ({perm_type:>9s}):  '
                      f'present {len(present_r):>4d}  '
                      f'missing {len(missing_r):>4d}')
                if args.verbose and missing_r:
                    for m in sorted(missing_r):
                        print(f'        - {m}')

    # ── Summary ────────────────────────────────────────────────────────
    print('\n' + '=' * 65)
    print('SUMMARY')
    print('=' * 65)
    print(f'  Analysis matrices:           {len(analysis_matrices)}')
    print(f'  After filters (target set):  {len(filtered_matrices)}')
    total_expected = len(filtered_matrices) * len(kernels) * len(all_reorderings) * len(ncols_values)
    total_present = len(df_op_f)
    print(f'  Expected operation rows:     {total_expected}  '
          f'(= {len(filtered_matrices)} matrices × {len(kernels)} kernels '
          f'× {len(all_reorderings)} reorderings × {len(ncols_values)} n_cols)')
    print(f'  Actual operation rows:       {total_present}')
    print(f'  Missing operation rows:      {max(0, total_expected - total_present)}')

    # ── targeted relaunch of missing/failed experiments via sbatchman ──────
    if args.perms or args.analysis or args.operations:
        _relaunch(args, df_op, df_an, filtered_matrices)


if __name__ == '__main__':
    main()
