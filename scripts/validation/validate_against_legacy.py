#!/usr/bin/env python3
"""Check wgbench's observables against the code that produced the paper.

This is a maintainer's check, not something a user needs to run: it calls the
original analysis (mdtraj, MDAnalysis, the legacy per-run script, the Fortran
ssVVCF binary and its FT.py) on the same frames as wgbench and reports the
largest differences. It needs those tools and the paper's analysis scripts.

    python validate_against_legacy.py \
        --frozen  frozen.xyz  --pdb end-2.pdb \
        --flexible flexible.xyz \
        --legacy-analysis ../../../19_FINAL_ANALYSIS/01_density/analyse-conv-parallel.py \
        --ssvvcf-exe   /path/to/ssVVCF_new/main.x \
        --ft-script    /path/to/py_scripts/FT.py \
        --workdir /tmp/validation

Use a short trajectory (a few thousand frames): the legacy orientation code
loops over molecules in Python.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from wgbench import observables as ob          # noqa: E402
from wgbench.xyzio import iter_frames, read_layout  # noqa: E402


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    den = np.max(np.abs(b)) or 1.0
    return float(np.max(np.abs(a - b)) / den)


def _stub_matplotlib():
    """The legacy scripts import pyplot for plots this check never draws."""
    import types
    try:
        import matplotlib.pyplot  # noqa: F401
        return
    except Exception:                                   # noqa: BLE001
        pass
    mpl = types.ModuleType("matplotlib")
    plt = types.ModuleType("matplotlib.pyplot")
    mpl.pyplot = plt
    sys.modules["matplotlib"] = mpl
    sys.modules["matplotlib.pyplot"] = plt


def load_legacy(path):
    """The per-run legacy script, minus its command line and main()."""
    _stub_matplotlib()
    src = open(path).read()
    src = src.split("# ==================================================\n"
                    "# MAIN\n")[0]
    old = sys.argv
    sys.argv = [path, ".", "n100", "19A", "frozen"]
    ns = {"__name__": "legacy"}
    try:
        exec(compile(src, path, "exec"), ns)
    finally:
        sys.argv = old
    return ns


def ours(frozen, flexible, dt, modes):
    lay = read_layout(frozen)
    acc = dict(
        rdf=ob.RDF(lay.symbols, lay.cell, stride=20),
        density=ob.Density(lay.symbols, lay.cell, stride=10),
        orientation=ob.Orientation(lay.symbols, lay.cell, stride=20),
        vdos=ob.VDOS(lay.symbols, dt),
        sfg=ob.SSVVCF(lay.symbols, lay.cell, dt, modes),
    )
    for b in iter_frames(frozen, want=("pos", "vel"), batch=1000, layout=lay):
        for a in acc.values():
            a.add(b)
    res = {k: a.result() for k, a in acc.items()}
    res["sfg_cf"] = {m: acc["sfg"].correlation(m) for m in modes}
    if flexible:
        lf = read_layout(flexible)
        wf = ob.WallForce(lf.symbols, lf.cell)
        for b in iter_frames(flexible, want=("forces",), batch=2000,
                             layout=lf):
            wf.add(b)
        res["friction"] = wf.result(dt_fs=dt)
    return res


def legacy(ns, frozen, pdb, workdir, dt, modes, exe, ft_script):
    out = {}
    trj = ns["load_with_cell"](frozen, top=pdb)
    out["rdf"] = ns["compute_all_rdfs"](trj, frame_frequency=20)
    del trj
    u = ns["load_universe_with_cell"](pdb, frozen)
    out["density"] = ns["compute_all_density_profiles"](
        u, delta=1.0, binsize=0.1, step=10)
    orient, _, dist = ns["compute_orientation_for_run"](
        topology_path=pdb, traj_path=frozen, nbins=100, frame_frequency=20,
        pbc_dimensions="xy", dt=1.0)
    out["orientation"] = {"water": orient["water"], "_raw_distances": dist}

    vel = os.path.join(workdir, "vel.xyz")
    ns["write_velocities_traj_all"](ns["parse_velocities_all"](frozen), vel)
    import mdtraj as mdt
    vt = mdt.load(vel, top=pdb)
    out["vdos"] = ns["compute_all_vdos"](vt, dt=dt)

    out["sfg"], out["sfg_cf"] = {}, {}
    if exe:
        n_atoms = int(open(frozen).readline())
        n_frames = sum(1 for _ in open(frozen)) // (n_atoms + 2)
        lay = read_layout(frozen)
        for m, (nmode, z1, z2) in modes.items():
            d = os.path.join(workdir, m)
            os.makedirs(d, exist_ok=True)
            # the Fortran reads its arguments into 30-character buffers
            link = os.path.join(d, "t.xyz")
            if not os.path.exists(link):
                os.symlink(os.path.abspath(frozen), link)
            subprocess.run([exe, "-f", "t.xyz", "-cell",
                            *[str(c) for c in lay.cell], "-lag", "1",
                            "-dt", str(dt / 1000.0), "-zref1", str(z1),
                            "-nmax", str(n_frames), "-zref2", str(z2),
                            "-nmode", str(nmode)],
                           cwd=d, check=True, stdout=subprocess.DEVNULL)
            env = dict(os.environ)
            env["PYTHONPATH"] = (os.path.dirname(ft_script) + os.pathsep
                                 + env.get("PYTHONPATH", ""))
            subprocess.run([sys.executable, ft_script, "ssVVCF_wcf.dat"],
                           cwd=d, check=True, stdout=subprocess.DEVNULL,
                           env=env)
            ft = np.loadtxt(os.path.join(d, "FT.dat"))
            cf = np.loadtxt(os.path.join(d, "ssVVCF_cf.dat"))
            out["sfg"][m] = (ft[:, 0], ft[:, 1])
            out["sfg_cf"][m] = cf[:, 1]

    return out


def friction_legacy(path, flexible):
    src = open(path).read().split("# =========================================="
                                  "================\n# Main")[0]
    ns = {"__name__": "legacy_friction"}
    exec(compile(src, path, "exec"), ns)
    frames = ns["load_trajectory_block"](flexible)
    pref, area, _, _ = ns["get_prefactor"](frames)
    fx, fy = ns["get_force_series"](frames)
    raw, _, _ = ns["integrate_lambda_vs_tau"](fx, fy, ns["tau_list_fs"],
                                              ns["time_step_fs"])
    lam = pref * ns["unit_conversion"] * raw
    return {"lambda_static": ns["get_lambda_static"](fx, fy),
            "lambda_converted": lam,
            "friction_gk": ns["fit_lambda"](ns["tau_list_fs"] / 1000.0, lam)[1]}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--pdb", required=True)
    ap.add_argument("--flexible")
    ap.add_argument("--legacy-analysis", required=True)
    ap.add_argument("--legacy-friction")
    ap.add_argument("--ssvvcf-exe")
    ap.add_argument("--ft-script")
    ap.add_argument("--workdir", default="./validation_work")
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--zref-top", nargs=2, type=float, default=(4.0, 5.0))
    ap.add_argument("--zref-bottom", nargs=2, type=float, default=(4.25, 5.25))
    a = ap.parse_args()
    os.makedirs(a.workdir, exist_ok=True)
    modes = {"mode2": (2, *a.zref_top), "mode3": (3, *a.zref_bottom)}

    print("wgbench ...")
    mine = ours(a.frozen, a.flexible, a.dt, modes)
    print("legacy ...")
    ns = load_legacy(a.legacy_analysis)
    old = legacy(ns, a.frozen, a.pdb, a.workdir, a.dt, modes, a.ssvvcf_exe,
                 a.ft_script)

    rows = []
    for sp in ("O-O", "H-O", "H-H"):
        o = old["rdf"].get(sp) or old["rdf"].get("-".join(sp.split("-")[::-1]))
        rows.append((f"rdf {sp} r", rel(mine["rdf"][sp][0], o[0])))
        rows.append((f"rdf {sp} g", rel(mine["rdf"][sp][1], o[1])))
    for sp in ("O", "H"):
        rows.append((f"density {sp} z", rel(mine["density"][sp][0],
                                           old["density"][sp][0])))
        rows.append((f"density {sp} rho", rel(mine["density"][sp][1],
                                             old["density"][sp][1])))
    mo, oo = mine["orientation"], old["orientation"]
    rows.append(("orientation z", rel(mo["water"][0], oo["water"][0])))
    ok = np.isfinite(oo["water"][1])
    rows.append(("orientation <cos>", rel(mo["water"][1][ok],
                                          oo["water"][1][ok])))
    rows.append(("orientation dist", rel(mo["_raw_distances"],
                                         oo["_raw_distances"])))
    for sp in ("O", "H"):
        rows.append((f"vdos {sp} nu", rel(mine["vdos"][sp][0],
                                          old["vdos"][sp][0])))
        rows.append((f"vdos {sp} I", rel(mine["vdos"][sp][1],
                                         old["vdos"][sp][1])))
    for m in old["sfg"]:
        rows.append((f"ssVVCF {m} C(t)", rel(mine["sfg_cf"][m],
                                             old["sfg_cf"][m])))
        rows.append((f"ssVVCF {m} freq", rel(mine["sfg"][m][0],
                                             old["sfg"][m][0])))
        rows.append((f"ssVVCF {m} Im chi2", rel(mine["sfg"][m][1],
                                                old["sfg"][m][1])))
    if a.flexible and a.legacy_friction:
        lf = friction_legacy(a.legacy_friction, a.flexible)
        mf = mine["friction"]
        for k in ("lambda_static", "lambda_converted", "friction_gk"):
            rows.append((f"friction {k}", rel(mf[k], lf[k])))

    print(f"\n{'quantity':28s} max |new - old| / max |old|")
    for k, v in rows:
        print(f"{k:28s} {v:.3e}")
    vel = os.path.join(a.workdir, "vel.xyz")
    if os.path.exists(vel):
        os.remove(vel)


if __name__ == "__main__":
    main()
