#!/usr/bin/env python3
"""One-off: refactor experiment YAMLs to the sbatchman>=2.0 `map` suite scheme.

For every experiment YAML under include/external/Reordering-for-blocks/yamls/
that declares a top-level ``variables.mtx`` file, this script:

  1. Replaces the single ``mtx: '<path>'`` line with a ``suite`` list plus an
     ``mtx`` map that names all three matrix suites (ai / extended / standard).
  2. Rewrites every ``{mtx}`` reference to ``{mtx[suite]}`` so the concrete
     matrix path is selected by the ``suite`` variable at launch time.

Selecting a suite then becomes:  sbatchman launch -f <yaml> -v suite=ai
(or use scripts/launch.py --ai -f <yaml>). The edit is purely textual so all
comments and formatting in the source YAMLs are preserved.

Run once from the repo root inside reorder_env:
    micromamba run -n reorder_env python scripts/_apply_suite_map.py
"""
import re
import sys
from pathlib import Path

YAMLS = Path(__file__).resolve().parents[1] / "include/external/Reordering-for-blocks/yamls"

SUITE_BLOCK = """  suite:
    - ai
    - extended
    - standard
  mtx:
    map:
      ai: /data/matrices/datasets/ai_matrices.txt
      extended: /data/matrices/datasets/matrices_extended.txt
      standard: /data/matrices/datasets/matrices_list_filtered.txt"""

# Matches the top-level variables.mtx line, e.g. "  mtx: '/data/....txt'"
MTX_LINE = re.compile(r"^( {2})mtx:\s*['\"]?[^'\"\n]+['\"]?\s*$", re.MULTILINE)


def transform(text: str) -> "tuple[str, int]":
    new_text, n = MTX_LINE.subn(SUITE_BLOCK, text, count=1)
    if n == 0:
        return text, 0
    # {mtx} -> {mtx[suite]}  (no {mtx_filename} or {mtx[...]} exist in these files)
    new_text = new_text.replace("{mtx}", "{mtx[suite]}")
    return new_text, n


def main() -> int:
    changed, skipped = [], []
    for path in sorted(YAMLS.glob("*.yaml")):
        text = path.read_text()
        # Only touch experiment files that actually declare a variables.mtx
        if not MTX_LINE.search(text):
            skipped.append(path.name)
            continue
        new_text, n = transform(text)
        if n == 0 or "{mtx[suite]}" not in new_text:
            skipped.append(path.name)
            continue
        path.write_text(new_text)
        changed.append(path.name)

    print("CHANGED:")
    for name in changed:
        print("  ", name)
    print("SKIPPED (no variables.mtx):")
    for name in skipped:
        print("  ", name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
