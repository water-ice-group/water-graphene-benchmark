#!/usr/bin/env python3
"""Run the paper's simulations with your own model (ASE molecular dynamics).

Produces exactly the trajectories compute_observables.py expects, with the
protocol of the paper:

    graphene-water, frozen sheet     12 replicas  -> RDF, density, orientation,
                                                     VDOS, VSFG
    graphene-water, flexible sheet   12 replicas  -> friction
    bulk water                        1 replica   -> bulk RDF and VDOS

Usage (a MACE model):

    python scripts/run_simulations.py --model my_model.model --device cuda

Any other ASE calculator, through a function of yours that returns it:

    python scripts/run_simulations.py --calculator mypackage.mymodule:make_calculator

Then:

    python scripts/compute_observables.py --name MyModel \\
        --frozen sims/frozen/run-*/prod.xyz --flexible sims/flexible/run-*/prod.xyz \\
        --bulk sims/bulk/run-*/prod.xyz --dt 1 --bulk-dt 4

Protocol (as in the paper's Methods):

    all systems     0.5 fs time step; Bussi (CSVR) thermostat, tau = 50 fs;
                    velocities drawn at 330 K; 60 ps of equilibration (25 ps
                    at 330 K, then 35 ps at 300 K), then production at 300 K
                    writing positions, momenta and forces.
    graphene-water  250 ps of production, a frame every 1 fs. Frozen: every
                    C atom fixed. Flexible: one C atom pinned along z only. A
                    soft harmonic wall at z = 34 A (k = 10 eV/A^2) keeps water
                    molecules from crossing the vacuum gap.
    bulk water      300 ps of production, a frame every 4 fs.

Starting structures are in reference_data/initial_structures/: the 12
equilibrated RPA/QZ configurations of the graphene-water slab (156 H2O on a
112-atom sheet, 17.290 x 17.112 x 34.41 A) and a 64-molecule bulk-water box
(12.42 A). Every run re-equilibrates them with your model first.

Each run is 620 000 MD steps (graphene) or 720 000 (bulk). Run replicas in
parallel on separate GPUs/jobs with --systems and --runs, e.g. one array job
per replica: --systems frozen --runs 3. Finished runs are skipped; a run that
was interrupted is started again from scratch.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INIT = os.path.join(HERE, "reference_data", "initial_structures")

PROTOCOL = {
    # system: (init file, dt fs, [(T K, ps), ...] equilibration, prod ps,
    #          write every n steps)
    "frozen": ("graphene_water.xyz", 0.5, [(330, 25.0), (300, 35.0)], 250.0, 2),
    "flexible": ("graphene_water.xyz", 0.5, [(330, 25.0), (300, 35.0)], 250.0, 2),
    "bulk": ("bulk_water.xyz", 0.5, [(330, 25.0), (300, 35.0)], 300.0, 8),
}
N_REPLICAS = {"frozen": 12, "flexible": 12, "bulk": 1}
TAUT_FS = 50.0
Z_WALL, K_WALL = 34.0, 10.0


def get_calculator(a):
    if a.model:
        from mace.calculators import MACECalculator
        return MACECalculator(model_paths=a.model, device=a.device,
                              default_dtype=a.dtype)
    mod, _, fn = a.calculator.partition(":")
    if not fn:
        raise SystemExit("--calculator must look like package.module:function")
    sys.path.insert(0, os.getcwd())
    return getattr(importlib.import_module(mod), fn)()


def upper_wall(indices):
    """Soft harmonic wall, V = k/2 (z - z_wall)^2 for z > z_wall (as in the
    paper's runs), acting on the water atoms."""
    from ase.constraints import FixConstraint

    class UpperZWall(FixConstraint):
        def __init__(self, idx, z_wall=Z_WALL, k=K_WALL):
            self.indices = np.asarray(idx, dtype=int)
            self.z_wall, self.k = float(z_wall), float(k)

        def get_removed_dof(self, atoms):
            return 0

        def adjust_positions(self, atoms, new):
            pass

        def adjust_forces(self, atoms, forces):
            z = atoms.positions[self.indices, 2]
            m = z > self.z_wall
            forces[self.indices[m], 2] -= self.k * (z[m] - self.z_wall)

        def adjust_potential_energy(self, atoms):
            z = atoms.positions[self.indices, 2]
            m = z > self.z_wall
            return 0.5 * self.k * float(np.sum((z[m] - self.z_wall) ** 2))

        def todict(self):
            return {"name": "UpperZWall",
                    "kwargs": {"idx": self.indices.tolist(),
                               "z_wall": self.z_wall, "k": self.k}}

    return UpperZWall(indices)


def constraints_for(system, atoms):
    from ase.constraints import FixAtoms, FixedPlane
    sym = np.array(atoms.get_chemical_symbols())
    carbon = np.where(sym == "C")[0]
    water = np.where(sym != "C")[0]
    if system == "bulk":
        return []
    cons = [upper_wall(water)]
    if system == "frozen":
        cons.insert(0, FixAtoms(indices=carbon))
    else:
        # flexible sheet: pin one C atom along z so the sheet cannot drift
        cons.insert(0, FixedPlane(indices=[int(carbon[0])], direction=[0, 0, 1]))
    return cons


def run_one(system, i, a, calc):
    from ase import units
    from ase.io import read, write
    from ase.md import MDLogger
    from ase.md.bussi import Bussi
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase.calculators.singlepoint import SinglePointCalculator

    init, dt, equil, prod_ps, every = PROTOCOL[system]
    scale = a.scale
    rdir = os.path.join(a.out, system, f"run-{i}")
    done = os.path.join(rdir, "DONE")
    if os.path.exists(done):
        print(f"{system} run-{i}: already finished, skipped")
        return
    os.makedirs(rdir, exist_ok=True)
    frames = read(os.path.join(INIT, init), ":")
    atoms = frames[(i - 1) % len(frames)].copy()
    atoms.pbc = True
    atoms.set_constraint(constraints_for(system, atoms))
    atoms.calc = calc
    rng = np.random.default_rng(
        a.seed + 1000 * i + {"frozen": 1, "flexible": 2, "bulk": 3}[system])
    MaxwellBoltzmannDistribution(atoms, temperature_K=equil[0][0], rng=rng)

    t0 = time.time()
    log = os.path.join(rdir, "md.log")
    for stage, (T, ps) in enumerate(equil, 1):
        n = int(round(ps * scale * 1000 / dt))
        dyn = Bussi(atoms, dt * units.fs, temperature_K=T,
                    taut=TAUT_FS * units.fs, rng=rng)
        dyn.attach(MDLogger(dyn, atoms, log, header=(stage == 1),
                            mode="a"), interval=200)
        print(f"{system} run-{i}: equilibration {stage}, {n} steps at {T} K")
        dyn.run(n)
    def snapshot():
        # ASE cannot store every constraint type in extended XYZ, so write a
        # copy without them, carrying the forces and energy already computed
        snap = atoms.copy()
        snap.set_constraint()
        snap.calc = SinglePointCalculator(
            snap, energy=atoms.get_potential_energy(),
            forces=atoms.get_forces())
        return snap

    write(os.path.join(rdir, "equilibrated.xyz"), snapshot(), format="extxyz")

    n = int(round(prod_ps * scale * 1000 / dt))
    prod = os.path.join(rdir, "prod.xyz")
    dyn = Bussi(atoms, dt * units.fs, temperature_K=300,
                taut=TAUT_FS * units.fs, rng=rng)
    dyn.attach(MDLogger(dyn, atoms, log, header=False, mode="a"),
               interval=200)
    with open(prod, "w") as fh:
        def frame():
            # positions, momenta and forces of this step
            write(fh, snapshot(), format="extxyz")
        dyn.attach(frame, interval=every)
        print(f"{system} run-{i}: production, {n} steps, a frame every "
              f"{every * dt:g} fs")
        dyn.run(n)
    with open(done, "w") as fh:
        fh.write(f"finished in {time.time() - t0:.0f} s\n")
    print(f"{system} run-{i}: done -> {prod}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", help="path to a MACE model file")
    src.add_argument("--calculator", metavar="MODULE:FUNCTION",
                     help="a function returning any ASE calculator")
    ap.add_argument("--device", default="cuda", help="for --model (cuda/cpu)")
    ap.add_argument("--dtype", default="float64", help="for --model")
    ap.add_argument("--systems", nargs="+", default=["frozen", "flexible", "bulk"],
                    choices=list(PROTOCOL))
    ap.add_argument("--runs", nargs="+", type=int, default=None,
                    help="replica numbers to run (default: all, 12 for the "
                         "graphene systems and 1 for bulk)")
    ap.add_argument("--out", default="sims", help="output directory")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiply every simulation length by this (e.g. "
                         "0.001 for a quick test of the setup)")
    a = ap.parse_args(argv)

    calc = get_calculator(a)
    for system in a.systems:
        runs = a.runs or list(range(1, N_REPLICAS[system] + 1))
        for i in runs:
            run_one(system, i, a, calc)
    print("\nnext: python scripts/compute_observables.py --name MyModel "
          f"--frozen {a.out}/frozen/run-*/prod.xyz "
          f"--flexible {a.out}/flexible/run-*/prod.xyz "
          f"--bulk {a.out}/bulk/run-*/prod.xyz --dt 1 --bulk-dt 4")
    return 0


if __name__ == "__main__":
    sys.exit(main())
