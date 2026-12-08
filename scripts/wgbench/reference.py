"""The reference bundle: every level of theory's reduced observables.

``benchmark_all_references.py`` reduces the raw analysis output of each level
of theory to a small, fixed form before scoring (per-run curves, the friction
aggregate, the population weights of the orientation bins). That reduced form
is all the scoring ever looks at, so shipping it is enough to score a new
model against all 25 levels of theory of the paper without the ~TB of
trajectories behind them.

The bundle is a single compressed ``.npz`` (no pickles: ``allow_pickle`` stays
off). Keys are paths:

    meta                                    JSON string (config, provenance,
                                            functionals, experimental VSFG
                                            descriptors)
    density/<fn>/<run>/<species>/{x,y}
    friction/<fn>/scalar                    [mean, sem, n_blocks]
    friction/<fn>/curve                     columns tau, lambda, sem
    orientation/<fn>/<run>/{x,y[,w]}
    rdf/<fn>/<run>/<pair>/{x,y}             interfacial runs
    rdf/<fn>/bulk/<pair>/{x,y}
    vdos/<fn>/<run>/<species>/{x,y}
    vdos/<fn>/bulk/<species>/{x,y}
    sfg/<fn>/<mode>/<run>/{x,y}

``<run>`` is a zero-padded index that preserves the order the original
loader saw the runs in (it matters: averaged reference curves live on the
grid of the first run).
"""

from __future__ import annotations

import json

import numpy as np

BUNDLE_SCHEMA = "wgbench-reference/1"


def _put(arrs, key, value):
    arrs[key] = np.asarray(value, dtype=float)


def save_bundle(path, data, meta, sfg_trim=None):
    """data: {property: {functional: reduced}} as benchmark_all_references
    .load_all returns it."""
    arrs = {}
    for prop, per_fn in data.items():
        for fn, d in per_fn.items():
            base = f"{prop}/{fn}"
            if prop == "density":
                for i, run in enumerate(d["runs"]):
                    for sp, (x, y) in run.items():
                        _put(arrs, f"{base}/{i:03d}/{sp}/x", x)
                        _put(arrs, f"{base}/{i:03d}/{sp}/y", y)
            elif prop == "friction":
                s = d["scalar"]
                _put(arrs, f"{base}/scalar",
                     [s["mean"], s["sem"], s["n_blocks"]])
                c = d["curve"]
                _put(arrs, f"{base}/curve",
                     np.column_stack([c["tau"], c["lam"], c["sem"]]))
            elif prop == "orientation":
                for i, run in enumerate(d["runs"]):
                    _put(arrs, f"{base}/{i:03d}/x", run["x"])
                    _put(arrs, f"{base}/{i:03d}/y", run["y"])
                    if run["w"] is not None:
                        _put(arrs, f"{base}/{i:03d}/w", run["w"])
            elif prop in ("rdf", "vdos"):
                for i, run in enumerate(d["runs"]):
                    for sp, (x, y) in run.items():
                        _put(arrs, f"{base}/{i:03d}/{sp}/x", x)
                        _put(arrs, f"{base}/{i:03d}/{sp}/y", y)
                for sp, (x, y) in (d.get("bulk") or {}).items():
                    _put(arrs, f"{base}/bulk/{sp}/x", x)
                    _put(arrs, f"{base}/bulk/{sp}/y", y)
            elif prop == "sfg":
                for m, runs in d["raw"].items():
                    for i, (x, y) in enumerate(runs):
                        x, y = np.asarray(x, float), np.asarray(y, float)
                        if sfg_trim is not None:
                            k = (x >= sfg_trim[0]) & (x <= sfg_trim[1])
                            x, y = x[k], y[k]
                        _put(arrs, f"{base}/{m}/{i:03d}/x", x)
                        _put(arrs, f"{base}/{m}/{i:03d}/y", y)
            else:
                raise ValueError(f"unknown property {prop}")
    meta = dict(meta, schema=BUNDLE_SCHEMA)
    arrs["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **arrs)


def load_bundle(path):
    """-> (data, meta), data in benchmark_all_references' reduced form."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    if meta.get("schema") != BUNDLE_SCHEMA:
        raise ValueError(f"{path}: not a {BUNDLE_SCHEMA} bundle")

    tree: dict = {}
    for key in z.files:
        if key == "meta":
            continue
        node = tree
        parts = key.split("/")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = z[key]

    data: dict = {}
    for prop, per_fn in tree.items():
        out = data.setdefault(prop, {})
        for fn, d in per_fn.items():
            if prop == "density":
                out[fn] = {"runs": [
                    {sp: (v["x"], v["y"]) for sp, v in d[r].items()}
                    for r in sorted(d)]}
            elif prop == "friction":
                mean, sem, nb = d["scalar"]
                c = d["curve"]
                out[fn] = {"scalar": {"mean": float(mean), "sem": float(sem),
                                      "n_blocks": int(nb)},
                           "curve": {"tau": c[:, 0], "lam": c[:, 1],
                                     "sem": c[:, 2]}}
            elif prop == "orientation":
                out[fn] = {"runs": [
                    {"x": d[r]["x"], "y": d[r]["y"], "w": d[r].get("w")}
                    for r in sorted(d)]}
            elif prop in ("rdf", "vdos"):
                runs = [{sp: (v["x"], v["y"]) for sp, v in d[r].items()}
                        for r in sorted(k for k in d if k != "bulk")]
                bulk = ({sp: (v["x"], v["y"]) for sp, v in d["bulk"].items()}
                        if "bulk" in d else None)
                out[fn] = {"runs": runs, "bulk": bulk}
            elif prop == "sfg":
                out[fn] = {"raw": {m: [(rr["x"], rr["y"])
                                       for _, rr in sorted(runs.items())]
                                   for m, runs in d.items()}}
    return data, meta
