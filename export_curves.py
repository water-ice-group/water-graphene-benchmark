#!/usr/bin/env python3
"""
Export the observable curves behind the scores, for the page's explorer.

The scores in ``data/scores_<REF>.json`` say how close two levels of theory
are. This writes the curves they were computed from, so the page can overlay
any approximation on any reference: one ``data/curves/<id>.json`` per level
of theory, read straight from the reference bundle
(``scripts/reference_data/reference_observables.npz``), which holds the same
reduced observables ``benchmark_all_references.py`` scores.

Every curve is prepared exactly as the scorer prepares it before comparing:

    rdf          replica mean of the interfacial RDFs (+ SEM), and the bulk RDF;
                 r converted from nm to angstrom
    density      replica mean O and H profiles (+ SEM), z measured from the
                 sheet (z - starting_c), and the contact-layer peaks
                 rho1, rho2 and rho2/rho1 of that mean profile
    orientation  replica mean <cos theta>(z) (+ SEM) and the replica-mean
                 population N(z) that weights each bin when this level of
                 theory is the reference
    vdos         replica mean interfacial VDOS (+ SEM) and the bulk VDOS,
                 cut at 4200 cm^-1 (the spectra are zero above)
    sfg          each replica through the non-Condon factor and the 1/omega
                 prefactor, normalised to its maximum, then averaged (+ SEM)
                 and renormalised; plus the descriptors of that mean spectrum
    friction     the Green-Kubo running integral lambda(tau) (+ SEM) and the
                 static force fluctuation term

The scores themselves are not recomputed here: d is the mean over replicas
of the agreement of each replica with the reference mean, so it cannot be
read off the two mean curves exactly. The page takes every number it prints
from the scores files and uses these curves only to draw.

Usage
-----
    python export_curves.py                 # every level of theory + experiment
    python export_curves.py --only RPA-QZ revPBE-D3-BJ

    # a model of your own (scripts/compute_observables.py output), so it can
    # be overlaid in the explorer too; the file is named after the directory,
    # which is the id score_method.py gives it
    python export_curves.py --observables observables/MyModel
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))

import benchmark_all_references as B                      # noqa: E402
from wgbench.reference import load_bundle                 # noqa: E402

DEFAULT_BUNDLE = os.path.join(HERE, "scripts", "reference_data",
                              "reference_observables.npz")
VDOS_MAX = 4200.0
SIG = 4


def q(a, sig=SIG):
    """Round to `sig` significant figures for a compact JSON."""
    out = []
    for v in np.asarray(a, float).ravel():
        out.append(None if not np.isfinite(v) else float(f"{v:.{sig}g}"))
    return out


def curve(x, y, s=None, xscale=1.0, xshift=0.0, xmax=None, xmin=None):
    x = np.asarray(x, float) * xscale - xshift
    m = np.ones_like(x, dtype=bool)
    if xmax is not None:
        m &= x <= xmax
    if xmin is not None:
        m &= x >= xmin
    out = {"x": q(x[m], 5), "y": q(np.asarray(y, float)[m])}
    if s is not None:
        out["s"] = q(np.asarray(s, float)[m], 2)
    return out


def mean_curve(curves):
    x, mu, sem, n = B.average_curves(curves)
    return x, mu, (sem if n > 1 else None), n


def export_one(fn, data, cfg):
    out = {"id": fn}

    if fn in data.get("rdf", {}):
        d = data["rdf"][fn]
        o = {"interfacial": {}, "bulk": {}}
        for sp in cfg["rdf_species"]:
            runs = [r[sp] for r in d["runs"] if sp in r]
            if runs:
                x, mu, s, n = mean_curve(runs)
                o["interfacial"][sp] = curve(x, mu, s, xscale=10.0)
                o["n_runs"] = n
            if d.get("bulk") and sp in d["bulk"]:
                bx, by = d["bulk"][sp]
                o["bulk"][sp] = curve(bx, by, xscale=10.0)
        out["rdf"] = o

    if fn in data.get("density", {}):
        d = data["density"][fn]
        o = {}
        for sp in cfg["density_species"]:
            runs = [r[sp] for r in d["runs"] if sp in r]
            if runs:
                x, mu, s, n = mean_curve(runs)
                o[sp] = curve(x, mu, s, xshift=cfg["starting_c"], xmin=0.0)
                o["n_runs"] = n
        r = B._density_ratio(d, cfg)
        if r is not None:
            o["ratio"] = {k: float(f"{r[k]:.5g}") for k in ("rho1", "rho2", "ratio")}
        o["windows"] = {"x1": cfg["x1"], "x2": cfg["x2"]}
        out["density"] = o

    if fn in data.get("orientation", {}):
        runs = data["orientation"][fn]["runs"]
        x0 = runs[0]["x"]
        ys = np.stack([np.interp(x0, r["x"], r["y"]) for r in runs])
        s = ys.std(0, ddof=1) / np.sqrt(len(runs)) if len(runs) > 1 else None
        o = curve(x0, ys.mean(0), s)
        _, _, w = B._average_orientation(runs)
        if w is not None:
            o["w"] = q(w / np.nanmax(w), 3)
        o["x_max"] = cfg["z_max"]
        o["n_runs"] = len(runs)
        out["orientation"] = o

    if fn in data.get("vdos", {}):
        d = data["vdos"][fn]
        o = {"interfacial": {}, "bulk": {}}
        for sp in cfg["vdos_species"]:
            runs = [r[sp] for r in d["runs"] if sp in r]
            if runs:
                x, mu, s, n = mean_curve(runs)
                o["interfacial"][sp] = curve(x, mu, s, xmax=VDOS_MAX)
                o["n_runs"] = n
            if d.get("bulk") and sp in d["bulk"]:
                bx, by = d["bulk"][sp]
                o["bulk"][sp] = curve(bx, by, xmax=VDOS_MAX)
        out["vdos"] = o

    if fn in data.get("sfg", {}):
        proc = B._sfg_processed(data["sfg"][fn], cfg)
        lo, hi = cfg["sfg_window"]
        o = {}
        for m in cfg["sfg_modes"]:
            if m not in proc or not proc[m]:
                continue
            x, mu, s, n = mean_curve(proc[m])
            if cfg["sfg_renormalise_ref"]:
                scale = np.nanmax(mu[B._window_mask(x, cfg["sfg_window"])])
                mu = mu / scale
                s = None if s is None else s / scale
            desc = B._extract_descriptors(x, mu, cfg["sfg_window"],
                                          cfg["sfg_width_method"],
                                          cfg["sfg_width_window"])
            c = curve(x, mu, s, xmin=lo, xmax=hi)
            c["desc"] = {k: (float(f"{v:.5g}") if np.isfinite(v) else None)
                         for k, v in desc.items()}
            c["n_runs"] = n
            o[m] = c
        out["sfg"] = o

    if fn in data.get("friction", {}):
        d = data["friction"][fn]
        c = d["curve"]
        o = curve(c["tau"], c["lam"], c["sem"])
        o["scalar"] = {"mean": float(f"{d['scalar']['mean']:.5g}"),
                       "sem": float(f"{d['scalar']['sem']:.3g}")}
        out["friction"] = o

    return out


def export_experiment(cfg):
    raw = B.load_sfg_experimental(cfg)
    if raw is None:
        return None
    lo, hi = cfg["sfg_window"]
    o = {}
    for m, (f, y) in raw.items():
        y = B._normalise_max(f, y, cfg["sfg_window"])
        desc = B._extract_descriptors(f, y, cfg["sfg_window"],
                                      cfg["sfg_width_method"],
                                      cfg["sfg_width_window"])
        c = curve(f, y, xmin=lo, xmax=hi)
        c["desc"] = {k: (float(f"{v:.5g}") if np.isfinite(v) else None)
                     for k, v in desc.items()}
        o[m] = c
    return {"id": "Experimental", "sfg": o}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default=DEFAULT_BUNDLE)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "data", "curves"))
    ap.add_argument("--only", nargs="+", help="export just these levels of theory")
    ap.add_argument("--observables", nargs="+", metavar="DIR",
                    help="also export these model directories, written by "
                         "scripts/compute_observables.py")
    ap.add_argument("--exclude", nargs="*", default=["PBE-DRSLL", "SCAN"],
                    help="levels of theory the page leaves out (default: the "
                         "two the paper excludes)")
    a = ap.parse_args(argv)

    data, meta = load_bundle(a.bundle)
    cfg = dict(B.CFG)
    cfg.update(meta.get("cfg", {}))
    cfg["sfg_expt_path"] = B.DEFAULT_SFG_EXPT_PATH

    fns = sorted({fn for prop in data.values() for fn in prop}
                 - set(a.exclude or ()))
    for path in a.observables or ():
        path = os.path.abspath(path.rstrip("/"))
        root, name = os.path.dirname(path), os.path.basename(path)
        for prop, spec in B.PROPERTY_SPEC.items():
            try:
                d = spec[0](root, root, name, cfg)
            except Exception as e:                       # noqa: BLE001
                print(f"  [warn] {name}/{prop}: {type(e).__name__}: {e}")
                d = None
            if d is not None:
                data.setdefault(prop, {})[name] = d
        if a.only is not None:
            a.only.append(name)
        fns.append(name)
    if a.only:
        fns = [f for f in fns if f in a.only]
    os.makedirs(a.out_dir, exist_ok=True)

    total = 0
    for fn in fns:
        path = os.path.join(a.out_dir, f"{fn}.json")
        with open(path, "w") as f:
            json.dump(export_one(fn, data, cfg), f, separators=(",", ":"))
        total += os.path.getsize(path)
    if not a.only or "Experimental" in a.only:
        e = export_experiment(cfg)
        if e is not None:
            path = os.path.join(a.out_dir, "Experimental.json")
            with open(path, "w") as f:
                json.dump(e, f, separators=(",", ":"))
            total += os.path.getsize(path)
            fns = fns + ["Experimental"]
    print(f"{len(fns)} files, {total/1e6:.2f} MB -> {a.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
