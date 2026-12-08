#!/usr/bin/env python3
"""Trajectories of one model -> the observables the paper scores.

Give it the replicas of your model's simulations, one trajectory file per
replica, and it writes every observable in the layout the scoring reads, under
``<out>/<name>/``. Replicas are what the error bars are made of: every
per-replica observable is scored separately and the scores averaged, exactly
as for the 12 (RPA/QZ: 20) replicas of each level of theory in the paper.

    python scripts/compute_observables.py --name MyModel --out observables \\
        --frozen   frozen_run1.xyz frozen_run2.xyz ... \\
        --flexible flexible_run1.xyz flexible_run2.xyz ... \\
        --bulk     bulk_run1.xyz \\
        --dt 1.0 --bulk-dt 2.0 --jobs 8

Three kinds of simulation feed the six observables:

  --frozen    water on a *frozen* graphene sheet        RDF, density, orientation,
                                                        VDOS, VSFG
  --flexible  water on a *flexible* graphene sheet,     friction
              with forces stored
  --bulk      bulk water (periodic box)                 the bulk half of RDF and VDOS

Any of them can be left out; the observables that need it are then skipped
and the scoring reports them as missing. A model with rigid water cannot
give VDOS or VSFG at all (``--properties`` lets you leave them out).

Trajectory requirements (see scripts/README.md for the full list): extended
XYZ as written by ASE (or plain XYZ plus ``--cell``), angstrom and eV/angstrom,
an orthorhombic cell, the graphene sheet below the water slab along z, the same
atoms in the same order in every frame, positions *not* wrapped back into the
cell between frames, and frames written every ``--dt`` fs. The paper used
the 17.290 x 17.112 x 34.41 A cell, 156 waters on 112 carbon atoms with the
sheet at z = 7.5 A, 300 K, frames every 1 fs for 250 ps after 60 ps of
equilibration, and bulk water of 64 molecules in a 12.42 A box, written
every 4 fs for 300 ps. Matching that is what makes the comparison like-for-like.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from wgbench import observables as ob                       # noqa: E402
from wgbench.xyzio import iter_frames, read_layout          # noqa: E402

SYSTEM = "19A"          # labels of the directory layout the scoring reads
N_TAG = "n100"
INTERFACIAL = ("rdf", "density", "orientation", "vdos", "sfg")
ALL_PROPERTIES = ("rdf", "density", "orientation", "vdos", "sfg", "friction")

# Sampling intervals of the original analysis, in fs, so that a trajectory
# written at another interval is sampled the same way in time.
INTERVAL_FS = {"rdf": 20.0, "density": 10.0, "orientation": 20.0,
               "vdos": 1.0, "bulk_rdf": 4.0, "bulk_vdos": 4.0}


def stride_for(interval_fs, dt_fs):
    return max(1, int(round(interval_fs / dt_fs)))


def run_dir(root, name, kind, i):
    return os.path.join(root, name, "gra-runs", kind, SYSTEM, f"run-{i}",
                        N_TAG)


def _dump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=4)
    os.replace(tmp, path)


_VDOS_REFS = None


def _vdos_refs():
    """H VDOS of every level of theory in the reference bundle (bulk and one
    interfacial replica each), for check_vdos_dt."""
    global _VDOS_REFS
    if _VDOS_REFS is None:
        _VDOS_REFS = []
        try:
            from wgbench import DEFAULT_BUNDLE
            from wgbench.reference import load_bundle
            data, _ = load_bundle(DEFAULT_BUNDLE)
            for v in data.get("vdos", {}).values():
                for c in ([v["bulk"]] if v["bulk"] else []) + v["runs"][:1]:
                    if "H" in c:
                        _VDOS_REFS.append(c["H"])
        except Exception:                                # noqa: BLE001
            pass
    return _VDOS_REFS


def check_vdos_dt(vdos, dt, where, threshold=0.8):
    """A wrong --dt rescales (and can alias) the frequency axis of the VDOS.
    Every H VDOS of the paper's 25 levels of theory agrees with at least one
    other to d >= 0.89, while a spectrum with the frame spacing off by a
    factor of two agrees with none of them beyond ~0.7; so a model whose H
    VDOS resembles none of them (d < 0.8) almost certainly has the wrong
    spacing."""
    refs = _vdos_refs()
    if "H" not in vdos or not refs:
        return None
    x, y = (np.asarray(v, float) for v in vdos["H"])
    best = 0.0
    for rx, ry in refs:
        yi = np.interp(rx, x, y)
        den = np.sum(np.abs(ry) + np.abs(yi))
        if den > 0:
            best = max(best, 1.0 - np.sum(np.abs(ry - yi)) / den)
    if best < threshold:
        return (f"[warn] {where}: the H VDOS resembles none of the paper's "
                f"(best agreement {100 * best:.0f}%). Is {dt} fs really the "
                f"spacing between frames? (--dt / --bulk-dt)")
    return None


def _write_ft(path, freq, sig):
    np.savetxt(path, np.column_stack([freq, sig]),
               header="freq_cm-1 ImChi2 (cosine transform of the ssVVCF, "
                      "before the non-Condon factor, the Q(w)/w^2 prefactor "
                      "and the normalisation, which the scoring applies)")


# ---------------------------------------------------------------------------
# VSFG windows
# ---------------------------------------------------------------------------

def sample_frames(path, layout, n_samples):
    """Positions of ~n_samples frames spread evenly through the file, read by
    seeking (no full pass). Each seek is followed by a resync onto the next
    frame boundary: a line holding the atom count that is followed, one frame
    later, by another such line (or the end of the file)."""
    n = layout.natoms
    size = os.path.getsize(path)
    want = str(n)
    out = []
    with open(path, "rb") as f:
        for s in np.linspace(0, size, n_samples, endpoint=False):
            f.seek(int(s))
            if s > 0:
                f.readline()                      # partial line
            buf = [f.readline() for _ in range(2 * (n + 2) + 2)]
            start = None
            for i, line in enumerate(buf[: n + 3]):
                if line.strip() == want.encode():
                    j = i + n + 2
                    if j >= len(buf) or not buf[j] or buf[j].strip() == want.encode():
                        start = i
                        break
            if start is None or start + n + 2 > len(buf):
                continue
            rows = [ln.split() for ln in buf[start + 2: start + 2 + n]]
            c = layout.columns["pos"]
            try:
                out.append(np.array([[float(r[c]), float(r[c + 1]),
                                      float(r[c + 2])] for r in rows]))
            except (ValueError, IndexError):
                continue
    return out


# Below this spread of O-H bond lengths (A) the water model is taken to be
# rigid. Flexible water at 300 K fluctuates by ~0.02-0.03 A; bonds held by
# SHAKE/SETTLE/RATTLE are fixed to within the precision of the file.
RIGID_OH_STD = 0.005


def oh_bond_spread(path, cell=None, n_samples=12):
    """Spread (std, A) and mean of the O-H bond lengths over frames sampled
    through the file, or None if the water topology cannot be built."""
    lay = read_layout(path, cell=cell)
    box = lay.cell if lay.cell is not None else np.full(3, 1e9)
    frames = sample_frames(path, lay, n_samples)
    if not frames:
        return None
    try:
        iO, iH1, iH2 = ob.water_topology(frames[0], lay.symbols, box)
    except ValueError:
        return None
    r = []
    for x in frames:
        for iH in (iH1, iH2):
            d = ob.mic(x[iH] - x[iO], box)
            r.append(np.sqrt((d * d).sum(axis=1)))
    r = np.concatenate(r)
    return {"std_A": float(r.std()), "mean_A": float(r.mean()),
            "frames_sampled": len(frames), "bonds": int(r.size)}


def check_rigid_water(a):
    """Drop VDOS and VSFG, with a warning, if the O-H bonds do not vibrate."""
    if a.assume_flexible or not ({"vdos", "sfg"} & set(a.properties)):
        return None
    groups = [("frozen", a.frozen), ("bulk", a.bulk)]
    found = {}
    for kind, files in groups:
        if not files:
            continue
        res = oh_bond_spread(files[0], a.cell)
        if res is not None:
            found[kind] = res
    rigid = {k: v for k, v in found.items() if v["std_A"] < RIGID_OH_STD}
    if not rigid:
        return {"rigid": False, "oh_bonds": found} if found else None
    dropped = [p for p in ("vdos", "sfg") if p in a.properties]
    a.properties = [p for p in a.properties if p not in ("vdos", "sfg")]
    where = ", ".join(f"{k} (O-H = {v['mean_A']:.4f} +/- {v['std_A']:.1e} A)"
                      for k, v in rigid.items())
    print(
        "\n  [WARNING] The O-H bonds of this model do not vibrate: their length\n"
        f"            is fixed in the {where} trajectories,\n"
        "            as for a rigid water model (SHAKE/SETTLE/RATTLE constraints).\n"
        "            The VDOS and VSFG spectra come from the O-H stretching\n"
        "            vibration, so they cannot be compared with the paper's and\n"
        f"            are skipped ({' and '.join({'vdos': 'VDOS', 'sfg': 'VSFG'}[d] for d in dropped)}). "
        "Everything else is computed as\n"
        "            usual; the overall score will be left blank, and the\n"
        "            structure score and friction can still be compared.\n"
        "            (If the bonds are in fact flexible, rerun with "
        "--assume-flexible.)\n")
    return {"rigid": True, "oh_bonds": found, "skipped": dropped}


def auto_sfg_windows(files, cell, n_samples=400, profile_out=None):
    """Windows from the O density around the slab centre, all replicas."""
    acc = None
    for p in files:
        lay = read_layout(p, cell=cell)
        if acc is None:
            acc = ob.CentredODensity(lay.symbols)
        for x in sample_frames(p, lay, n_samples):
            acc.add_frame(x)
    z, rho = acc.profile()
    modes, (zn, zp) = ob.sfg_windows_from_profile(z, rho)
    if profile_out:
        np.savetxt(profile_out, np.column_stack([z, rho]),
                   header=(f"O number density (A^-3) vs z (A) from the mean O "
                           f"height; Gibbs dividing surfaces z- = {zn:.3f}, "
                           f"z+ = {zp:.3f}; top (air-water) window "
                           f"{modes['mode2'][1]:.2f}-{modes['mode2'][2]:.2f}, "
                           f"bottom (graphene-water) window "
                           f"{modes['mode3'][1]:.2f}-{modes['mode3'][2]:.2f}"))
    return modes, {"gibbs_dividing_surfaces_A": [zn, zp],
                   "frames_sampled": acc.n_frames,
                   "rule": (f"top window centred {ob.SFG_TOP_OFFSET} A inside "
                            f"z+, bottom {ob.SFG_BOTTOM_OFFSET} A inside z-, "
                            f"{ob.SFG_RAMP} A ramps, rounded to "
                            f"{ob.SFG_ROUND} A")}


# ---------------------------------------------------------------------------
# One replica of each kind
# ---------------------------------------------------------------------------

def process_frozen(path, i, a, sfg_modes):
    out = run_dir(a.out, a.name, "frozen", i)
    os.makedirs(out, exist_ok=True)
    tag = f"{SYSTEM}_{N_TAG}_run-{i}"
    files = {"rdf": f"rdfs_{tag}.pkl", "density": f"density_{tag}.pkl",
             "orientation": f"orientation_{tag}.pkl",
             "vdos": f"vdos_{tag}.pkl", "sfg": "FT_mode3.dat"}
    todo = [p for p in INTERFACIAL if p in a.properties and
            (a.overwrite or not os.path.exists(os.path.join(out, files[p])))]
    if not todo:
        return f"frozen run-{i}: all observables present, skipped"

    lay = read_layout(path, cell=a.cell)
    if lay.cell is None:
        raise ValueError(f"{path}: no Lattice in the file, pass --cell")
    dt = a.dt
    acc = {}
    if "rdf" in todo:
        acc["rdf"] = ob.RDF(lay.symbols, lay.cell,
                            stride=stride_for(INTERVAL_FS["rdf"], dt))
    if "density" in todo:
        acc["density"] = ob.Density(lay.symbols, lay.cell,
                                    stride=stride_for(INTERVAL_FS["density"], dt))
    if "orientation" in todo:
        acc["orientation"] = ob.Orientation(
            lay.symbols, lay.cell,
            stride=stride_for(INTERVAL_FS["orientation"], dt),
            wall_z=a.wall_z)
    if "vdos" in todo:
        if lay.velocity_source is None:
            raise ValueError(f"{path}: VDOS needs velocities or momenta")
        acc["vdos"] = ob.VDOS(lay.symbols, dt,
                              stride=stride_for(INTERVAL_FS["vdos"], dt))
    if "sfg" in todo:
        acc["sfg"] = ob.SSVVCF(lay.symbols, lay.cell, dt, sfg_modes)
    want = ("pos", "vel") if "vdos" in acc else ("pos",)

    t0 = time.time()
    n = 0
    for b in iter_frames(path, want=want, batch=a.batch, layout=lay,
                         max_frames=a.max_frames):
        for x in acc.values():
            x.add(b)
        n += b["pos"].shape[0]
    if n == 0:
        raise ValueError(f"{path}: no frames read")

    warn = None
    for p, x in acc.items():
        if p == "sfg":
            for m, (freq, sig) in x.result().items():
                _write_ft(os.path.join(out, f"FT_{m}.dat"), freq, sig)
        else:
            r = x.result()
            if p == "vdos":
                warn = check_vdos_dt(r, dt, f"frozen run-{i}")
            _dump(r, os.path.join(out, files[p]))
    with open(os.path.join(out, "wgbench_run.json"), "w") as f:
        json.dump({"trajectory": os.path.abspath(path), "frames": n,
                   "dt_fs": dt, "cell_A": lay.cell.tolist(),
                   "computed": sorted(acc),
                   "sfg_windows": {m: list(v) for m, v in sfg_modes.items()}
                   if "sfg" in acc else None,
                   "seconds": round(time.time() - t0, 1)}, f, indent=1)
    return (f"frozen run-{i}: {n} frames, {', '.join(sorted(acc))} "
            f"({time.time() - t0:.0f} s)" + (f"\n  {warn}" if warn else ""))


def process_flexible(path, i, a):
    out = run_dir(a.out, a.name, "flexible", i)
    os.makedirs(out, exist_ok=True)
    blk = os.path.join(out, "friction_block.npz")
    if os.path.exists(blk) and not a.overwrite:
        return f"flexible run-{i}: friction present, skipped"
    lay = read_layout(path, cell=a.cell)
    if lay.cell is None:
        raise ValueError(f"{path}: no Lattice in the file, pass --cell")
    if not lay.has_forces:
        raise ValueError(f"{path}: friction needs the forces in the file")
    t0 = time.time()
    wf = ob.WallForce(lay.symbols, lay.cell)
    for b in iter_frames(path, want=("forces",), batch=a.batch, layout=lay,
                         max_frames=a.max_frames):
        wf.add(b)
    r = wf.result(dt_fs=a.dt, T=a.temperature)
    np.savez(blk, **{k: np.asarray(v) for k, v in r.items()})
    np.savetxt(os.path.join(out, "lambda_fft_vs_tau.dat"),
               np.column_stack([r["tau_list_fs"] / 1000.0, r["lambda_raw"],
                                r["lambda_converted"]]),
               header="tau_ps lambda_raw_eV2_Aminus2_fs lambda_1e4_N_s_mminus3",
               fmt="%.10e", comments="")
    with open(os.path.join(out, "wgbench_run.json"), "w") as f:
        json.dump({"trajectory": os.path.abspath(path),
                   "frames": r["n_frames"], "dt_fs": a.dt,
                   "temperature_K": a.temperature,
                   "lambda_static_eV2_A-2": r["lambda_static"],
                   "friction_gk_1e4_N_s_m-3": r["friction_gk"],
                   "tau_F_fs": r["tau_F_fs"],
                   "seconds": round(time.time() - t0, 1)}, f, indent=1)
    return (f"flexible run-{i}: {r['n_frames']} frames, lambda_GK = "
            f"{r['friction_gk']:.3f} x 1e4 N s m^-3 ({time.time() - t0:.0f} s)")


def process_bulk(path, i, a):
    out = os.path.join(a.out, a.name, "bulk-runs", N_TAG, "replicas",
                       f"run-{i}")
    os.makedirs(out, exist_ok=True)
    want_p = [p for p in ("rdf", "vdos") if p in a.properties]
    done = all(os.path.exists(os.path.join(out, f"{p}.pkl")) for p in want_p)
    if done and not a.overwrite:
        return f"bulk run-{i}: present, skipped"
    lay = read_layout(path, cell=a.cell)
    if lay.cell is None:
        raise ValueError(f"{path}: no Lattice in the file, pass --cell")
    dt = a.bulk_dt
    acc = {}
    if "rdf" in want_p:
        acc["rdf"] = ob.RDF(lay.symbols, lay.cell,
                            stride=stride_for(INTERVAL_FS["bulk_rdf"], dt))
    if "vdos" in want_p:
        if lay.velocity_source is None:
            raise ValueError(f"{path}: VDOS needs velocities or momenta")
        acc["vdos"] = ob.VDOS(lay.symbols, dt,
                              stride=stride_for(INTERVAL_FS["bulk_vdos"], dt))
    want = ("pos", "vel") if "vdos" in acc else ("pos",)
    t0 = time.time()
    n = 0
    for b in iter_frames(path, want=want, batch=a.batch, layout=lay,
                         max_frames=a.max_frames):
        for x in acc.values():
            x.add(b)
        n += b["pos"].shape[0]
    warn = None
    for p, x in acc.items():
        r = x.result()
        if p == "vdos":
            warn = check_vdos_dt(r, dt, f"bulk run-{i}")
        _dump(r, os.path.join(out, f"{p}.pkl"))
    with open(os.path.join(out, "wgbench_run.json"), "w") as f:
        json.dump({"trajectory": os.path.abspath(path), "frames": n,
                   "dt_fs": dt, "cell_A": lay.cell.tolist(),
                   "seconds": round(time.time() - t0, 1)}, f, indent=1)
    return (f"bulk run-{i}: {n} frames ({time.time() - t0:.0f} s)"
            + (f"\n  {warn}" if warn else ""))


# ---------------------------------------------------------------------------
# Aggregates
# ---------------------------------------------------------------------------

def aggregate_friction_dir(a):
    base = os.path.join(a.out, a.name, "gra-runs", "flexible", SYSTEM)
    blocks, labels = [], []
    for i in range(1, len(a.flexible) + 1):
        p = os.path.join(base, f"run-{i}", N_TAG, "friction_block.npz")
        if os.path.exists(p):
            z = np.load(p)
            blocks.append({k: (z[k].item() if z[k].ndim == 0 else z[k])
                           for k in z.files})
            labels.append(f"run-{i}")
    if not blocks:
        return None
    g = ob.aggregate_friction(blocks)
    out = os.path.join(base, f"{N_TAG}_aggregate")
    os.makedirs(out, exist_ok=True)
    sv = lambda k, v: np.save(os.path.join(out, k), np.asarray(v))  # noqa: E731
    sv("lambda_static_blocks.npy", g["lambda_static_blocks"])
    sv("lambda_static_mean.npy", g["lambda_static"][0])
    sv("lambda_static_std.npy", g["lambda_static"][1])
    sv("lambda_static_sem.npy", g["lambda_static"][2])
    sv("friction_gk_blocks.npy", g["friction_gk_blocks"])
    sv("friction_gk_mean.npy", g["friction_gk"][0])
    sv("friction_gk_std.npy", g["friction_gk"][1])
    sv("friction_gk_sem.npy", g["friction_gk"][2])
    sv("tau_F_blocks_fs.npy", g["tau_F_blocks"])
    sv("tau_F_mean_fs.npy", g["tau_F"][0])
    sv("tau_F_std_fs.npy", g["tau_F"][1])
    sv("tau_F_sem_fs.npy", g["tau_F"][2])
    sv("friction_lambda_stack.npy", g["lambda_stack"])
    sv("friction_lambda_mean.npy", g["lambda_mean"])
    sv("friction_lambda_sem.npy", g["lambda_sem"])
    sv("friction_lambda_std.npy", g["lambda_std"])
    sv("fit_params_mean_curve.npy", g["fit_params_mean_curve"])
    sv("friction_from_mean_curve.npy", g["friction_from_mean_curve"])
    sv("n_blocks.npy", g["n_blocks"])
    sv("tau_list_fs.npy", g["tau_list_fs"])
    sv("tau_list_ps.npy", g["tau_list_fs"] / 1000.0)
    with open(os.path.join(out, "block_labels.txt"), "w") as f:
        f.write("\n".join(labels) + "\n")
    np.savetxt(os.path.join(out, "lambda_fft_vs_tau_average.dat"),
               np.column_stack([g["tau_list_fs"] / 1000.0, g["lambda_mean"],
                                g["lambda_sem"], g["lambda_std"]]),
               header="tau_ps lambda_mean_1e4_N_s_mminus3 lambda_sem lambda_std",
               fmt="%.10e", comments="")
    return (f"friction: {g['n_blocks']} replicas, lambda_GK = "
            f"{g['friction_gk'][0]:.3f} +/- {g['friction_gk'][2]:.3f} "
            f"x 1e4 N s m^-3")


def _mean_curves(dicts):
    keys = set(dicts[0])
    for d in dicts[1:]:
        keys &= set(d)
    out = {}
    for k in sorted(keys):
        x0 = np.asarray(dicts[0][k][0], float)
        ys = [np.interp(x0, np.asarray(d[k][0], float),
                        np.asarray(d[k][1], float)) for d in dicts]
        out[k] = (x0, np.mean(ys, axis=0))
    return out


def aggregate_bulk(a):
    base = os.path.join(a.out, a.name, "bulk-runs", N_TAG)
    msg = []
    for p, stem in (("rdf", "rdfs"), ("vdos", "vdos")):
        if p not in a.properties:
            continue
        ds = []
        for i in range(1, len(a.bulk) + 1):
            f = os.path.join(base, "replicas", f"run-{i}", f"{p}.pkl")
            if os.path.exists(f):
                with open(f, "rb") as fh:
                    ds.append(pickle.load(fh))
        if not ds:
            continue
        # one bulk curve per model, as in the paper: the replicas' mean
        _dump({"test_" + p: _mean_curves(ds)},
              os.path.join(base, f"{stem}_{N_TAG}.pkl"))
        msg.append(f"bulk {p}: mean of {len(ds)} replica(s)")
    return "; ".join(msg) or None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _run(task):
    kind, path, i, a, modes = task
    try:
        if kind == "frozen":
            return True, process_frozen(path, i, a, modes)
        if kind == "flexible":
            return True, process_flexible(path, i, a)
        return True, process_bulk(path, i, a)
    except Exception as e:                               # noqa: BLE001
        return False, (f"{kind} run-{i} ({path}) FAILED: "
                       f"{type(e).__name__}: {e}\n{traceback.format_exc()}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True,
                    help="label of the model (no spaces or slashes); it "
                         "becomes the directory name and the id the scores "
                         "are reported under")
    ap.add_argument("--out", default="observables",
                    help="root directory; the model goes in <out>/<name>/")
    ap.add_argument("--frozen", nargs="+", default=[], metavar="XYZ",
                    help="replicas with a frozen graphene sheet")
    ap.add_argument("--flexible", nargs="+", default=[], metavar="XYZ",
                    help="replicas with a flexible graphene sheet "
                         "(forces needed)")
    ap.add_argument("--bulk", nargs="+", default=[], metavar="XYZ",
                    help="bulk-water replicas")
    ap.add_argument("--dt", type=float, default=1.0,
                    help="fs between frames of the --frozen/--flexible "
                         "files (default 1.0, as in the paper)")
    ap.add_argument("--bulk-dt", type=float, default=None,
                    help="fs between frames of the --bulk files "
                         "(default: --dt)")
    ap.add_argument("--cell", nargs=3, type=float, default=None,
                    metavar=("LX", "LY", "LZ"),
                    help="orthorhombic box in A, for files without a "
                         "Lattice (all files must share it)")
    ap.add_argument("--properties", nargs="+", default=list(ALL_PROPERTIES),
                    choices=ALL_PROPERTIES)
    ap.add_argument("--sfg-window-top", nargs=2, type=float, metavar=("Z1", "Z2"),
                    help="VSFG window of the air-water side (A from the slab "
                         "centre); default: derived from the density")
    ap.add_argument("--sfg-window-bottom", nargs=2, type=float,
                    metavar=("Z1", "Z2"),
                    help="VSFG window of the graphene side; default: derived "
                         "from the density")
    ap.add_argument("--wall-z", type=float, default=None,
                    help="height of the graphene sheet for the orientation "
                         "profile (default: lowest atom of the first frame)")
    ap.add_argument("--temperature", type=float, default=300.0,
                    help="K, for the Green-Kubo prefactor")
    ap.add_argument("--jobs", type=int, default=1,
                    help="replicas processed in parallel")
    ap.add_argument("--batch", type=int, default=1000,
                    help="frames read at a time")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="only read this many frames per file (testing)")
    ap.add_argument("--overwrite", action="store_true",
                    help="recompute observables that already exist")
    ap.add_argument("--assume-flexible", action="store_true",
                    help="skip the check for rigid O-H bonds (which otherwise "
                         "drops the VDOS and VSFG for rigid water models)")
    a = ap.parse_args(argv)

    if any(c in a.name for c in "/ \\"):
        ap.error("--name may not contain spaces or slashes")
    if a.bulk_dt is None:
        a.bulk_dt = a.dt
    a.properties = list(a.properties)
    if not (a.frozen or a.flexible or a.bulk):
        ap.error("give at least one of --frozen, --flexible, --bulk")
    for p in a.frozen + a.flexible + a.bulk:
        if not os.path.isfile(p):
            ap.error(f"no such file: {p}")
    if "friction" in a.properties and not a.flexible:
        print("[note] no --flexible trajectories: friction is skipped")
    if set(INTERFACIAL) & set(a.properties) and not a.frozen:
        print("[note] no --frozen trajectories: RDF/density/orientation/"
              "VDOS/VSFG at the interface are skipped")
    if {"rdf", "vdos"} & set(a.properties) and not a.bulk:
        print("[note] no --bulk trajectories: RDF and VDOS are scored on "
              "the interface alone, which is not what the paper's scores "
              "average over")

    root = os.path.join(a.out, a.name)
    os.makedirs(root, exist_ok=True)
    prov_path = os.path.join(root, "wgbench_provenance.json")

    # rigid water models have no O-H stretch: no VDOS, no VSFG
    rigid_note = check_rigid_water(a)

    # VSFG windows: one pair for the whole model, as in the paper
    modes, wnote = {}, None
    if "sfg" in a.properties and a.frozen:
        if a.sfg_window_top and a.sfg_window_bottom:
            modes = {"mode2": (2, *a.sfg_window_top),
                     "mode3": (3, *a.sfg_window_bottom)}
            wnote = {"rule": "given on the command line"}
        else:
            print("choosing the VSFG windows from the O density ...")
            prof = os.path.join(root, "sfg_window_density.dat")
            modes, wnote = auto_sfg_windows(a.frozen, a.cell,
                                            profile_out=prof)
            if a.sfg_window_top:
                modes["mode2"] = (2, *a.sfg_window_top)
            if a.sfg_window_bottom:
                modes["mode3"] = (3, *a.sfg_window_bottom)
        for m, (k, z1, z2) in modes.items():
            side = "air-water (top)" if k == 2 else "graphene-water (bottom)"
            print(f"  {m} {side}: zref1 = {z1:.2f} A, zref2 = {z2:.2f} A")
        if wnote and "gibbs_dividing_surfaces_A" in wnote:
            zn, zp = wnote["gibbs_dividing_surfaces_A"]
            print(f"  (Gibbs dividing surfaces at {zn:.2f} and {zp:.2f} A "
                  f"from the slab centre, {wnote['frames_sampled']} frames)")
            print(
                "  [note] These windows come from an automatic rule (top centred "
                f"{ob.SFG_TOP_OFFSET} A inside z+, bottom {ob.SFG_BOTTOM_OFFSET} A\n"
                "         inside z-), which reproduces the paper's hand-picked "
                "windows to ~0.25 A. For\n"
                "         the most accurate comparison, plot the O density "
                "profile written to\n"
                f"         {prof}\n"
                "         check the Gibbs dividing surfaces, and set the windows "
                "by hand with\n"
                "         --sfg-window-top Z1 Z2 --sfg-window-bottom Z1 Z2 "
                "(A from the slab centre).")

    tasks = ([("frozen", p, i, a, modes) for i, p in enumerate(a.frozen, 1)]
             + [("flexible", p, i, a, None) for i, p in enumerate(a.flexible, 1)
                if "friction" in a.properties]
             + [("bulk", p, i, a, None) for i, p in enumerate(a.bulk, 1)
                if {"rdf", "vdos"} & set(a.properties)])
    print(f"{len(tasks)} trajectories, {a.jobs} at a time")
    failed = []
    if a.jobs > 1:
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            futs = [ex.submit(_run, t) for t in tasks]
            for fu in as_completed(futs):
                ok, msg = fu.result()
                print(("  " if ok else "  [error] ") + msg, flush=True)
                if not ok:
                    failed.append(msg)
    else:
        for t in tasks:
            ok, msg = _run(t)
            print(("  " if ok else "  [error] ") + msg, flush=True)
            if not ok:
                failed.append(msg)

    for agg in ((aggregate_friction_dir(a) if a.flexible and
                 "friction" in a.properties else None),
                (aggregate_bulk(a) if a.bulk else None)):
        if agg:
            print("  " + agg)

    prov = {
        "name": a.name,
        "written": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(), "numpy": np.__version__,
        "frozen": [os.path.abspath(p) for p in a.frozen],
        "flexible": [os.path.abspath(p) for p in a.flexible],
        "bulk": [os.path.abspath(p) for p in a.bulk],
        "dt_fs": a.dt, "bulk_dt_fs": a.bulk_dt,
        "temperature_K": a.temperature,
        "properties": a.properties,
        "sfg_windows": {m: list(v) for m, v in modes.items()},
        "sfg_window_choice": wnote,
        "oh_bond_check": rigid_note,
        "max_frames": a.max_frames,
        "failed": failed,
    }
    with open(prov_path, "w") as f:
        json.dump(prov, f, indent=1)
    print(f"\nobservables of {a.name} in {root}")
    if failed:
        print(f"{len(failed)} trajectory(ies) failed; see above")
        return 1
    print(f"next: python scripts/score_method.py {root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
