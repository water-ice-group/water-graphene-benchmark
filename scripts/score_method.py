#!/usr/bin/env python3
"""Score one or more models against the paper's levels of theory.

Takes the observables written by ``compute_observables.py`` and the reference
bundle (``reference_data/reference_observables.npz``, the reduced observables
of the 25 levels of theory of the paper) and runs the paper's scoring, i.e.
``benchmark_all_references.py``, with the new model(s) added:

    python scripts/score_method.py observables/MyModel
    python scripts/score_method.py observables/ModelA observables/ModelB \\
        --display "Model A" "Model B" --out scores_mymodels

It prints the model's six individual scores against RPA/QZ (or ``--ref``),
its structure / dynamics / overall scores and where that places it among the
functionals of the paper, and writes, under ``--out``:

    summary.csv, summary.md   the table that is printed
    pairwise_scores.csv       every (reference, test, observable, sub-metric)
    pairwise_values.csv       friction and rho2/rho1 values behind the scores
    reference_consensus.csv   mean rank of each test over all references
    matrices/                 N x N score matrices
    scores_experimental.csv   VSFG of every test against experiment
    methods.json              display name / colour / family of the new models

That directory is a drop-in for the website's data export:

    python export_web_data.py --refs all --from-benchmark <out> --relative-paths
    python sync_inline_baseline.py
    python -m http.server          # then open http://localhost:8000

Every score is the symmetric Bray-Curtis agreement of Eq. S11, in [0, 1].
Adding a model never changes the score of any other pair; it only changes
the kappa normalisation of the columns it joins (kappa is relative to the
spread of the tests scored against the same reference).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from wgbench import DEFAULT_BUNDLE, benchmark        # noqa: E402
from wgbench.reference import load_bundle            # noqa: E402

STRUCTURE = ("rdf", "density", "orientation")
DYNAMICS = ("vdos", "sfg", "friction")
ORDER = STRUCTURE + DYNAMICS
LABELS = {"rdf": "RDF", "density": "Density", "orientation": "Orientation",
          "vdos": "VDOS", "sfg": "VSFG", "friction": "Friction"}
# Left out of the paper's rankings and of the website (see export_web_data.py)
EXCLUDED = {"PBE-DRSLL"}
NEW_FAMILY = "This work"
NEW_COLORS = ["#d62728", "#ff7f0e", "#e377c2", "#bcbd22", "#17becf",
              "#8c564b", "#9467bd", "#2ca02c"]


def load_method(B, path, cfg, properties):
    """Reduced observables of one model directory (<root>/<name>)."""
    path = os.path.abspath(path.rstrip("/"))
    root, name = os.path.dirname(path), os.path.basename(path)
    if not os.path.isdir(path):
        raise FileNotFoundError(path)
    got = {}
    for p in properties:
        loader = B.PROPERTY_SPEC[p][0]
        try:
            d = loader(root, root, name, cfg)
        except Exception as e:                           # noqa: BLE001
            print(f"  [warn] {name}/{p}: {type(e).__name__}: {e}")
            d = None
        if d is not None:
            got[p] = d
    return name, got


def experimental_scores(B, data, tests, cfg, desc):
    """run_experimental_sfg(), from the stored experimental descriptors."""
    if not desc:
        return None
    ctx = {"desc": desc}
    per = {}
    for t in tests:
        if t in data.get("sfg", {}):
            per[t] = B.score_sfg(ctx, data["sfg"][t], cfg)
    if not per:
        return None
    B._normalise_kappa(per)
    return per


def summarise(results, exp, ref, names, all_tests):
    """Rows of the summary table: new models first, then the paper's."""
    primary = {p: B_PRIMARY[p] for p in ORDER}

    def d_of(test, p):
        rec = results.get(p, {}).get(ref, {}).get(test, {}).get(primary[p])
        if rec is None or not np.isfinite(rec["d"]):
            return np.nan, np.nan
        return rec["d"], rec["d_sem"]

    rows = []
    for t in all_tests:
        if t == ref:
            continue
        r = {"test": t, "new": t in names}
        for p in ORDER:
            r[p], r[p + "_sem"] = d_of(t, p)
        for grp, ps in (("structure", STRUCTURE), ("dynamics", DYNAMICS),
                        ("overall", ORDER)):
            v = [r[p] for p in ps]
            s = [r[p + "_sem"] for p in ps]
            if all(np.isfinite(v)):
                r[grp] = float(np.mean(v))
                r[grp + "_sem"] = float(np.sqrt(np.sum(np.square(s))) / len(s))
            else:
                r[grp], r[grp + "_sem"] = np.nan, np.nan
        e = (exp or {}).get(t, {}).get("combined")
        r["sfg_vs_experiment"] = e["d"] if e else np.nan
        rows.append(r)
    paper = [r for r in rows if not r["new"] and r["test"] not in EXCLUDED
             and np.isfinite(r["overall"])]
    for r in rows:
        if r["new"] and np.isfinite(r["overall"]):
            better = sum(1 for q in paper if q["overall"] > r["overall"])
            r["rank_among_paper"] = f"{better + 1} of {len(paper) + 1}"
        else:
            r["rank_among_paper"] = ""
    return rows


B_PRIMARY: dict = {}


def fmt(v, s=None, pct=True):
    if v is None or not np.isfinite(v):
        return "--"
    k = 100.0 if pct else 1.0
    if s is None or not np.isfinite(s):
        return f"{v * k:.1f}"
    return f"{v * k:.1f} ± {s * k:.1f}"


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("methods", nargs="+", metavar="DIR",
                    help="model directories written by compute_observables.py "
                         "(<out>/<name>)")
    ap.add_argument("--display", nargs="+", default=None,
                    help="display names, one per model (default: the "
                         "directory names)")
    ap.add_argument("--colors", nargs="+", default=None,
                    help="hex colours for the website, one per model")
    ap.add_argument("--family", default=NEW_FAMILY,
                    help=f"family label on the website (default: "
                         f"'{NEW_FAMILY}')")
    ap.add_argument("--bundle", default=DEFAULT_BUNDLE)
    ap.add_argument("--ref", default="RPA-QZ",
                    help="reference of the printed summary (default RPA-QZ)")
    ap.add_argument("--references", nargs="+", default=None,
                    help="references to score against in the CSVs (default: "
                         "every level of theory, new models included)")
    ap.add_argument("-o", "--out", default="scores",
                    help="output directory (default ./scores)")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args(argv)

    B = benchmark()
    B_PRIMARY.update({p: B.PROPERTY_SPEC[p][3] for p in B.ALL_PROPERTIES})
    data, meta = load_bundle(a.bundle)
    cfg = dict(B.CFG)
    for k, v in meta["cfg"].items():
        cfg[k] = tuple(v) if isinstance(v, list) else v
    cfg["sfg_expt_path"] = None
    properties = list(B.ALL_PROPERTIES)
    paper = list(meta["functionals"])

    names = []
    for path in a.methods:
        name, got = load_method(B, path, cfg, properties)
        if name in paper:
            sys.exit(f"{name} is already a level of theory of the paper; "
                     "choose another --name in compute_observables.py")
        if name in names:
            sys.exit(f"two models are called {name}")
        if not got:
            sys.exit(f"no observables found under {path}")
        for p, d in got.items():
            data.setdefault(p, {})[name] = d
        missing = [LABELS[p] for p in ORDER if p not in got]
        print(f"{name}: {', '.join(LABELS[p] for p in ORDER if p in got)}"
              + (f"   (missing: {', '.join(missing)})" if missing else ""))
        prov = os.path.join(path, "wgbench_provenance.json")
        if os.path.exists(prov):
            with open(prov) as fh:
                chk = (json.load(fh) or {}).get("oh_bond_check") or {}
            if chk.get("rigid"):
                print(f"  [note] {name} has rigid O-H bonds, so its VDOS and VSFG "
                      "were not computed; its overall and dynamics scores are "
                      "left blank, its structure score and friction stand.")
        names.append(name)

    tests = paper + names
    refs = a.references or tests
    unknown = [r for r in refs + [a.ref] if r not in tests]
    if unknown:
        sys.exit(f"unknown reference(s): {', '.join(unknown)}")
    results = B.run_all_vs_all(data, refs if a.ref in refs else refs + [a.ref],
                               tests, properties, cfg, verbose=not a.quiet)
    exp = experimental_scores(
        B, data, tests, cfg,
        (meta.get("sfg_experimental") or {}).get("descriptors"))
    B.write_outputs(results, a.out, properties, cfg, verbose=not a.quiet,
                    exp_results=exp)

    # website metadata for the new models
    disp = a.display or names
    if len(disp) != len(names):
        sys.exit("--display needs one name per model")
    cols = a.colors or NEW_COLORS
    meta_out = [{"id": n, "display": d, "color": cols[i % len(cols)],
                 "family": a.family} for i, (n, d) in enumerate(zip(names, disp))]
    with open(os.path.join(a.out, "methods.json"), "w") as f:
        json.dump({"methods": meta_out}, f, indent=1)

    rows = summarise(results, exp, a.ref, names, tests)
    cols_csv = (["test", "new"] + [x for p in ORDER for x in (p, p + "_sem")]
                + ["structure", "structure_sem", "dynamics", "dynamics_sem",
                   "overall", "overall_sem", "sfg_vs_experiment",
                   "rank_among_paper"])
    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reference"] + cols_csv)
        for r in rows:
            w.writerow([a.ref] + [r[c] if not isinstance(r[c], float)
                                  else f"{r[c]:.6f}" for c in cols_csv])

    ref_disp = "RPA/QZ" if a.ref == "RPA-QZ" else a.ref
    head = ("| | " + " | ".join(LABELS[p] for p in ORDER)
            + " | Structure | Dynamics | Overall | Rank |")
    lines = [f"# Scores against {ref_disp} (%, mean ± s.e.m. over replicas)",
             "", head, "|" + "---|" * 11]
    shown = [r for r in rows if r["new"]]
    paper_rows = sorted((r for r in rows if not r["new"]
                         and r["test"] not in EXCLUDED),
                        key=lambda r: -(r["overall"] if np.isfinite(r["overall"])
                                        else -1))
    for r in shown + paper_rows:
        name = f"**{r['test']}**" if r["new"] else r["test"]
        lines.append("| " + name + " | "
                     + " | ".join(fmt(r[p], r[p + "_sem"]) for p in ORDER)
                     + f" | {fmt(r['structure'])} | {fmt(r['dynamics'])} | "
                     f"{fmt(r['overall'])} | {r['rank_among_paper']} |")
    if exp:
        lines += ["", "VSFG against experiment (Wang et al. 2024): "
                  + ", ".join(f"{r['test']} {fmt(r['sfg_vs_experiment'])}"
                              for r in shown)]
    md = "\n".join(lines) + "\n"
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(md)

    print()
    print(f"Scores against {ref_disp}, in % (mean ± s.e.m. over replicas)")
    w0 = max(12, max(len(n) for n in names) + 2)
    print(f"{'':{w0}s}" + "".join(f"{LABELS[p]:>14s}" for p in ORDER)
          + f"{'Structure':>11s}{'Dynamics':>10s}{'Overall':>9s}  Rank")
    for r in shown:
        print(f"{r['test']:{w0}s}"
              + "".join(f"{fmt(r[p], r[p + '_sem']):>14s}" for p in ORDER)
              + f"{fmt(r['structure']):>11s}{fmt(r['dynamics']):>10s}"
                f"{fmt(r['overall']):>9s}  {r['rank_among_paper']}")
        if np.isfinite(r["sfg_vs_experiment"]):
            print(f"{'':{w0}s}VSFG against experiment: "
                  f"{fmt(r['sfg_vs_experiment'])}")
    best = paper_rows[:3]
    print("\nbest of the paper, for comparison: "
          + ", ".join(f"{r['test']} {fmt(r['overall'])}" for r in best))
    print(f"\nwrote {a.out}/ (summary.md, pairwise_scores.csv, ...)")
    print(f"website: python export_web_data.py --refs all --from-benchmark "
          f"{a.out} --relative-paths && python sync_inline_baseline.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
