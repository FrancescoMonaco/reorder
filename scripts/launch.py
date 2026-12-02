#!/usr/bin/env python3
"""Suite-aware launcher for the Reordering-for-blocks SbatchMan YAMLs.

Every experiment YAML declares all of its matrix suites in a single ``mtx``
map and references matrices as ``{mtx[suite]}``:

    variables:
      suite: [ai, extended, standard]
      mtx:
        map:
          ai:       /data/matrices/datasets/ai_matrices.txt
          extended: /data/matrices/datasets/matrices_extended.txt
          standard: /data/matrices/datasets/matrices_list_filtered.txt

This wrapper turns a friendly ``--ai`` / ``--extended`` / ``--standard`` flag
into the equivalent SbatchMan variable filter (``-v suite=<name>``) and then
forwards every other argument to ``sbatchman launch`` unchanged.

Requires SbatchMan >= 2.0 (the ``map`` variable feature).

Usage (inside the reorder_env micromamba environment):

    micromamba run -n reorder_env python scripts/launch.py --ai \
        -f include/external/Reordering-for-blocks/yamls/perms_random_ai.yaml

    micromamba run -n reorder_env python scripts/launch.py --standard \
        -f include/external/Reordering-for-blocks/yamls/operations_row_reorder.yaml --dry-run

Any extra arguments (e.g. --dry-run, --force, -t TAG, --ignore-archived) are
passed straight through to ``sbatchman launch``.
"""
import argparse
import shutil
import subprocess
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="launch.py",
        description="Launch Reordering-for-blocks experiments on a chosen matrix suite.",
        allow_abbrev=False,
    )
    suite = parser.add_mutually_exclusive_group(required=True)
    suite.add_argument("--ai", action="store_const", const="ai", dest="suite",
                       help="SPRINkLE AI matrices (ai_matrices.txt).")
    suite.add_argument("--extended", action="store_const", const="extended", dest="suite",
                       help="Extended SuiteSparse set (matrices_extended.txt).")
    suite.add_argument("--standard", action="store_const", const="standard", dest="suite",
                       help="Filtered/standard set (matrices_list_filtered.txt).")
    parser.add_argument("-f", "--file", required=True,
                        help="Experiment YAML (forwarded to 'sbatchman launch -f').")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    # Everything we do not recognise is forwarded to sbatchman verbatim
    # (e.g. --dry-run, --force, -t TAG, --ignore-archived).
    args, passthrough = parser.parse_known_args(argv)

    sbatchman = shutil.which("sbatchman")
    if sbatchman:
        cmd = [sbatchman, "launch"]
    else:  # Fall back to the same interpreter/env (module entry point).
        cmd = [sys.executable, "-m", "sbatchman.cli", "launch"]

    cmd += ["-f", args.file, "-v", f"suite={args.suite}"]
    cmd += passthrough

    print(f"[launch.py] suite = {args.suite}")
    print("[launch.py] $ " + " ".join(cmd), file=sys.stderr)
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
