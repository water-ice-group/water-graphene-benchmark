#!/usr/bin/env python3
"""Re-score the reference bundle and compare with the committed matrix.

The bundle is only useful if scoring from it gives the paper's numbers. This
re-runs the full all-vs-all scoring on the bundle alone and compares the
result, line by line, with ``benchmark_all_references/pairwise_scores.csv``
and ``scores_experimental.csv`` (the files the website is built from).
Anyone can run it; it needs nothing outside the repository.

    python scripts/validation/check_bundle.py

After a deliberate change to the scoring, ``--write`` regenerates the two
committed CSVs from the bundle instead of comparing against them (then
re-export the website: export_web_data.py + sync_inline_baseline.py).
"""

from __future__ import annotations

import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from wgbench import DEFAULT_BUNDLE, REPO_ROOT, benchmark   # noqa: E402
from wgbench.reference import load_bundle                  # noqa: E402


def main():
    write = "--write" in sys.argv[1:]
    B = benchmark()
    data, meta = load_bundle(DEFAULT_BUNDLE)
    cfg = dict(B.CFG)
    for k, v in meta["cfg"].items():
        cfg[k] = tuple(v) if isinstance(v, list) else v
    fns = meta["functionals"]
    props = list(B.ALL_PROPERTIES)
    results = B.run_all_vs_all(data, fns, fns, props, cfg, verbose=False)
    desc = meta["sfg_experimental"]["descriptors"]
    exp = {t: B.score_sfg({"desc": desc}, data["sfg"][t], cfg) for t in fns}
    B._normalise_kappa(exp)

    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        B.write_outputs(results, tmp, props, cfg, verbose=False,
                        exp_results=exp)
        for name in ("pairwise_scores.csv", "scores_experimental.csv"):
            if write:
                import shutil
                shutil.copy(os.path.join(tmp, name),
                            os.path.join(REPO_ROOT, "benchmark_all_references",
                                         name))
                print(f"wrote benchmark_all_references/{name}")
                continue
            new = open(os.path.join(tmp, name)).read().splitlines()
            old = open(os.path.join(REPO_ROOT, "benchmark_all_references",
                                    name)).read().splitlines()
            diff = [(i, a, b) for i, (a, b) in enumerate(zip(new, old))
                    if a != b]
            same = not diff and len(new) == len(old)
            ok &= same
            print(f"{name:26s} {len(new):6d} rows  "
                  f"{'identical' if same else f'{len(diff)} rows differ'}")
            for i, a, b in diff[:5]:
                print(f"   row {i}\n     bundle   : {a}\n     committed: {b}")
    if write:
        return 0
    print("OK: the bundle reproduces the committed scores" if ok
          else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
