# Scoring your own model

These scripts score any model of the graphene–water interface (a
machine-learned potential, a force field, another DFT functional) exactly the
way the paper scores its 24 XC approximations. They can:

1. **run the simulations for you.** `run_simulations.py` is a ready-made ASE
   driver: give it a MACE model, or any ASE calculator, and it runs the paper's
   simulations from the paper's starting structures. It writes the
   trajectories in the form the analysis needs: extended XYZ with positions,
   **momenta** (for the VDOS) and **forces** (for the friction), every 1 fs at
   the interface and every 4 fs in bulk water.
2. **compute the six observables** from those trajectories, or from any you
   already have;
3. **score** each observable against RPA/QZ and every level of theory in the
   paper, and optionally add your model to the website, next to the paper's
   results.

```
 your model ──► run_simulations.py (ASE) ──► sims/  (or your own trajectories)
                                                 │
                                                 ▼
 your trajectories ──► compute_observables.py ──► observables/<name>/
                                                         │
    the paper's observables (reference_data/) ───► score_method.py ──► scores/
                                                                         │
                     export_web_data.py + sync_inline_baseline.py ◄──────┘
                                        │
                                        ▼
                         the website, with your model on it
```

**Contents:** [Quick start](#quick-start) ·
[1. Simulations](#1-run-the-simulations) ·
[2. Observables](#2-compute-the-observables) ·
[3. Scores](#3-score) ·
[4. Website](#4-put-your-model-on-the-website) ·
[Troubleshooting](#troubleshooting) ·
[Validation](#how-we-know-the-numbers-are-the-papers) ·
[Files](#files)

## Quick start

**You need** Python ≥ 3.8 with `numpy`, `scipy` and `pandas`. Nothing else:
no mdtraj, MDAnalysis or compiler.

```sh
pip install -r scripts/requirements.txt
```

**Run** (from the repository root). If you don't have the simulations yet,
step 0 runs them for you with the paper's protocol (needs ASE ≥ 3.23 and,
for MACE models, `mace-torch`; see [step 1](#1-run-the-simulations)):

```sh
# 0. (optional) your model -> the paper's simulations, in sims/
python scripts/run_simulations.py --model my_model.model --device cuda

# 1. trajectories -> observables (about 8 min per 250 ps replica and core)
python scripts/compute_observables.py --name MyModel \
    --frozen   sims/frozen/run-*/prod.xyz \
    --flexible sims/flexible/run-*/prod.xyz \
    --bulk     sims/bulk/run-*/prod.xyz \
    --dt 1 --bulk-dt 4 --jobs 6

# 2. observables -> scores (seconds)
python scripts/score_method.py observables/MyModel --display "My model"
```

**You get** a table like this one (also in `scores/summary.md`):

```
Scores against RPA/QZ, in % (mean ± s.e.m. over replicas)
          RDF      Density   Orientation   VDOS        VSFG        Friction    Structure  Dynamics  Overall  Rank
MyModel   96.5±0.0 93.9±4.0  46.8±1.3      85.7±0.1    84.3±4.5    90.1±3.3    79.1       86.7      82.9     8 of 24
          VSFG against experiment: 86.7
```

Here "Rank" is where the overall score would place your model among the
functionals of the paper.

**Try it first on a few frames.** Add `--max-frames 5000` to step 1 to check
that your files are read correctly before the full run.

## 1. Run the simulations

### The easy way: `run_simulations.py`

Give it your model and it runs all three kinds of simulation with the paper's
protocol (0.5 fs time step, Bussi thermostat at 300 K, 60 ps of equilibration;
frozen or flexible sheet; see the table below), from the paper's starting
structures. It writes exactly the files the next step reads:
`sims/<system>/run-<i>/prod.xyz`, in extended XYZ with **positions, momenta and
forces** at every saved frame (every 1 fs for graphene–water, 4 fs for bulk).
So the VDOS, the VSFG and the friction all have what they need, with no
conversion.

```sh
pip install "ase>=3.23" mace-torch          # mace-torch only for MACE models
python scripts/run_simulations.py --model my_model.model --device cuda
```

Any other model that has an ASE calculator works through a small function of
yours that returns it:

```python
# my_calc.py
def make_calculator():
    from my_package import MyCalculator
    return MyCalculator("weights.pt", device="cuda")
```
```sh
python scripts/run_simulations.py --calculator my_calc:make_calculator
```

| option | meaning |
|---|---|
| `--systems` | any of `frozen flexible bulk` (default: all three) |
| `--runs` | which replicas, e.g. `--runs 3` (default: 1–12 for the graphene systems, 1 for bulk) |
| `--out` | output directory (default `sims/`) |
| `--scale 0.001` | shorten every stage by this factor: a quick check that your model and setup run |
| `--device`, `--dtype` | for `--model` (default `cuda`, `float64`) |

The output is `sims/<system>/run-<i>/prod.xyz` (plus `md.log`,
`equilibrated.xyz`, and a `DONE` marker when finished; finished runs are
skipped if you run the command again).

**Cost.** At 0.5 fs, a graphene run is 620 000 MD steps (60 ps of
equilibration and 250 ps of production) and the bulk run 720 000 (60 + 300 ps):
25 simulations in all. They are independent, so run them in parallel, one per GPU
or job, e.g. an array job with
`--systems frozen --runs $SLURM_ARRAY_TASK_ID`. The production files are large
(~30 GB per graphene replica, since every 1 fs is written); compute the
observables (step 2) and then delete them if space is short.

### The protocol, if you run the simulations yourself

The six observables come from three kinds of simulation. Run each as several
independent **replicas** (different initial velocities). Each replica is
scored separately, and the error bars are the standard error across replicas,
as for the 12 replicas (20 for RPA/QZ) behind every level of theory in the
paper.

| simulation | gives | the paper's setup |
|---|---|---|
| water on a **frozen** graphene sheet | RDF, density, orientation, VDOS, VSFG | 156 H₂O on a 112-atom sheet at z = 7.5 Å; cell 17.290 × 17.112 × 34.41 Å; 300 K (CSVR thermostat, τ = 0.05 ps); 0.5 fs time step; 60 ps equilibration (25 ps at 330 K, then 35 ps at 300 K) + 250 ps production; **frames every 1 fs, with velocities** |
| water on a **flexible** graphene sheet | friction | the same, with the sheet free to move; **frames every 1 fs, with forces** |
| **bulk** water | the bulk half of the RDF and VDOS scores | 64 H₂O in a 12.42 Å cubic box; 0.5 fs time step; 60 ps equilibration (as above) + 300 ps production at 300 K; frames every 4 fs, with velocities |

**Match this setup as closely as you can.** The scores compare whole curves,
and the RDFs and density profiles are normalised by the full cell, so a
different cell, slab thickness or temperature shows up in the score as if it
were a difference between models.

**Trajectory files.** One file per replica:

- **Format:** extended XYZ as written by ASE (`ase.io.write(..., format="extxyz")`),
  which stores the cell (`Lattice=`) and the per-atom columns (`Properties=`).
  - Frozen and bulk runs need positions plus velocities or momenta.
  - Flexible runs need positions plus forces.
  - Plain XYZ (`symbol x y z`) works for the observables that need positions
    only (RDF, density, orientation, VSFG); give the cell with `--cell LX LY LZ`.
- **Units:** positions in Å, forces in eV/Å. Velocities can be in any unit:
  only the VDOS uses them, and it is normalised.
- **Geometry:** an orthorhombic cell, with the graphene sheet *below* the water
  slab along z and vacuum above it.
- **Atoms:** the same atoms in the same order in every frame, with elements
  `C`, `O`, `H`. For the friction, every atom that is not O or H counts as the
  wall.
- **Unwrapped positions:** atoms should not be wrapped back into the cell
  between frames (ASE does not wrap).
- **Constant interval:** every frame written at the same interval, given as
  `--dt` in fs. The VSFG takes velocities from differences of consecutive
  positions, so it needs frames every 1 fs to resolve the O–H stretch.

**Rigid water models** (e.g. TIP4P/2005, SPC/E, or any model whose O–H bonds
are held fixed by SHAKE, SETTLE or RATTLE) have no O–H vibration, so they
cannot give a VDOS or VSFG. You don't need to do anything about it:
`compute_observables.py` measures the O–H bond lengths before it starts. If
they do not vibrate, it prints a warning, skips the VDOS and VSFG, and
computes everything else as usual. The four remaining observables (RDF,
density, orientation, friction) are scored, and so is the structure score; the
dynamics and overall scores are left blank.

## 2. Compute the observables

```sh
python scripts/compute_observables.py --name MyModel \
    --frozen   frozen/run-*/traj.xyz \
    --flexible flexible/run-*/traj.xyz \
    --bulk     bulk/traj.xyz \
    --dt 1 --bulk-dt 4 --jobs 6
```

| option | meaning |
|---|---|
| `--name` | a label for your model (no spaces). Do not reuse the name of a functional in the paper |
| `--frozen` / `--flexible` / `--bulk` | the trajectory files, one per replica. Any of the three can be left out, and the observables that need it are then skipped |
| `--dt`, `--bulk-dt` | fs between frames in the interfacial and bulk files |
| `--out` | where to write (default `observables/`) |
| `--jobs N` | process N trajectories in parallel. Give each a share of the cores, e.g. `OMP_NUM_THREADS=4 ... --jobs 8` on 32 cores |
| `--properties` | compute only some observables, e.g. `rdf density orientation friction` |
| `--sfg-window-top`, `--sfg-window-bottom` | set the VSFG windows by hand (see below) |
| `--max-frames N` | read only the first N frames of each file (for testing) |
| `--overwrite` | recompute observables that already exist (by default they are kept, so an interrupted run picks up where it stopped) |
| `--assume-flexible` | skip the rigid-water check (see step 1); only needed if it ever misjudges a flexible model |

Each file is read once, in batches, so memory stays around 1 GB however long
the trajectory is. A 250 ps replica (250 000 frames, ~30 GB) takes about 8
minutes on one core, most of it spent reading the file.

**What is computed** for each replica, with the conventions of the paper's
own analysis (checked against it; see [Validation](#how-we-know-the-numbers-are-the-papers)):

| observable | definition |
|---|---|
| RDF | O–O, O–H, H–H; 150 bins on (0, L_min/2), minimum image, every 20 fs. Distances in nm, as in the paper's analysis |
| density | mass density of O and H along z, 0.1 Å bins, every 10 fs |
| orientation | ⟨cos θ⟩ of the water dipole against the distance from the sheet, every 20 fs |
| VDOS | Fourier transform of the O and H velocity autocorrelation (2 ps Hann window), normalised |
| VSFG | Im χ⁽²⁾ from the surface-specific velocity–velocity correlation function (ssVVCF; Eq. S10), separately for the air–water (top) and graphene–water (bottom) interfaces. The non-Condon factor μ′(ω)α′(ω) and the 1/ω prefactor of Eq. S10 are applied when scoring, followed by normalisation to the dangling O–H peak |
| friction | the Green–Kubo running integral λ(τ) of the in-plane force on the sheet, and its static part ⟨F²⟩, per replica and averaged |

**The VSFG windows.** The VSFG counts only the water molecules near each
interface, selected by a window that switches on over 1 Å between `zref1` and
`zref2` (Å from the centre of the water slab).
- **Default (automatic):** the windows are placed from your model's own oxygen
  density. The top window is centred 3.1 Å inside the upper Gibbs dividing
  surface and the bottom one 2.0 Å inside the lower one, rounded to 0.25 Å.
  This reproduces the windows used in the paper to within about 0.25 Å.
- **Most accurate (recommended):** set them by hand, as the paper did. The
  script saves the density profile it used, with the dividing surfaces in its
  header, to `observables/<name>/sfg_window_density.dat`. Plot it, choose the
  windows, and re-run only the VSFG:

  ```sh
  python scripts/compute_observables.py --name MyModel --frozen frozen/run-*/traj.xyz \
      --properties sfg --overwrite --sfg-window-top 4.25 5.25 --sfg-window-bottom 4.5 5.5
  ```

  (These are the RPA/QZ windows, as an example.)

**Output.** Everything goes into `observables/<name>/`, in the layout the
scoring reads, plus a `wgbench_provenance.json` that records the input files,
frame counts and VSFG windows. (Folder names such as `19A` and `n100` are
labels from the paper's analysis.)

## 3. Score

```sh
python scripts/score_method.py observables/MyModel --display "My model"
```

This compares your model with the paper's 25 levels of theory, using their
observables from `reference_data/reference_observables.npz` and the paper's
own scoring code (`benchmark_all_references.py`, imported unchanged). It
prints the summary table and writes, to `scores/`:

| file | contents |
|---|---|
| `summary.md`, `summary.csv` | your model's six scores against RPA/QZ with standard errors; structure, dynamics and overall scores; rank among the paper's functionals; VSFG score against experiment. The paper's functionals are listed for comparison |
| `pairwise_scores.csv` | every score: each level of theory (yours included) against each other one, with all sub-scores |
| `scores_experimental.csv` | every VSFG score against experiment |
| `pairwise_values.csv`, `reference_consensus.csv`, `matrices/` | the friction and ρ₂/ρ₁ values behind the scores, mean ranks across references, N × N score matrices |
| `methods.json` | display name, colour and family of your model, for the website |

Useful options:
- `--ref revPBE-D3-BJ`: summarise against another reference.
- `--out DIR`: write somewhere other than `scores/`.
- `--colors "#d62728"`: set your model's colour on the website.

Several models can be scored together:
`score_method.py observables/A observables/B --display "Model A" "Model B"`.

Adding your model never changes the score of any other pair.

## 4. Put your model on the website

From the repository root, after step 3:

```sh
python export_web_data.py --refs all --from-benchmark scores benchmark_force_fields --relative-paths
python sync_inline_baseline.py
python export_curves.py --observables observables/MyModel
python -m http.server            # then open http://localhost:8000
```

Your model then appears in every figure of the page, as a family of its own
(a triangle in the structure–dynamics plot, its own block of bars), and the
third line puts its curves in the Observable Explorer, next to the paper's. This
overwrites `data/` and `index.html`, so do it on a copy or a branch of the
repository if you want to keep the published page.

## Troubleshooting

**"the H VDOS resembles none of the paper's … Is X fs really the spacing between frames?"**
`--dt` (or `--bulk-dt`) does not match the files. A wrong interval rescales
the frequency axis. The check compares your VDOS with the 25 of the paper, which
all agree with each other to at least 89%.

**"WARNING: The O-H bonds of this model do not vibrate"**
Your model keeps its O–H bonds at a fixed length (a rigid water model), so the
VDOS and VSFG are skipped and everything else is computed. This is expected
for rigid models. The check flags bonds whose length varies by less than
0.005 Å, while flexible water at 300 K varies by about 0.025 Å. If your
model really is flexible, rerun with `--assume-flexible`.

**"no velocities or momenta stored" / "friction needs the forces in the file"**
The file lacks the columns that observable needs (see the file requirements in
step 1). Write them with ASE, or leave the observable out with `--properties`.

**"no Lattice in the file, pass --cell"**
Plain XYZ files carry no cell. Give it as `--cell LX LY LZ` (Å).

**"O atoms do not have exactly two H in the first frame"**
The VSFG assumes neat water. It also fails if the positions are badly wrapped,
or if the H atoms are not within 1.35 Å of an oxygen in the first frame.

**The friction looks very noisy, or the fit warns.**
The Green–Kubo fit needs long trajectories: hundreds of ps per replica and
several replicas. Short test runs (`--max-frames`) give meaningless friction
values.

**The run stopped halfway.**
Run the same command again: finished observables are kept and only the missing
ones are computed.

## How we know the numbers are the paper's

* **The scoring is the paper's code**, unchanged. Re-scoring the reference
  data alone reproduces all 22 300 scores the website is built from, byte for
  byte. Anyone can check this in about 10 s:

  ```sh
  python scripts/validation/check_bundle.py
  ```

* **The observables match the paper's analysis.** They were compared with the
  original code (mdtraj, MDAnalysis, the original analysis scripts and the
  Fortran ssVVCF program) on production trajectories, using
  `scripts/validation/validate_against_legacy.py`:
  - VSFG agrees to 10⁻¹³, friction to 10⁻⁹, and VDOS, density and
    orientation to 10⁻⁶–10⁻⁸. The RDF agrees to 10⁻⁵, the precision of
    mdtraj's single-precision arithmetic.
  - Complete 250 ps replicas of RPA/QZ and RPA/TZ, reprocessed with these
    scripts, reproduce the observables stored from the paper's analysis.

## Files

| | |
|---|---|
| `run_simulations.py` | step 1 (optional): your model → the paper's simulations, with ASE |
| `compute_observables.py` | step 2: trajectories → observables |
| `score_method.py` | step 3: observables → scores, and the website's input |
| `requirements.txt` | the three Python packages needed |
| `wgbench/` | the code behind them: XYZ reader (`xyzio.py`), observables (`observables.py`), reference data I/O (`reference.py`) |
| `reference_data/reference_observables.npz` | the observables of the paper's 25 levels of theory, which your model is scored against |
| `reference_data/initial_structures/` | starting structures: the 12 equilibrated RPA/QZ graphene–water configurations and the bulk-water box |
| `reference_data/experimental_vsfg_wang2024.csv` | the measured HD-VSFG spectra (Wang et al., *Angew. Chem. Int. Ed.* **63**, e202319503 (2024)): frequency (cm⁻¹), air–water, air–graphene–water |
| `validation/check_bundle.py` | checks that the reference data reproduce the website's scores; `--write` regenerates them after a change to the scoring |
| `validation/validate_against_legacy.py` | maintainers: compares the observables with the paper's original analysis code |
| `build_reference_bundle.py` | maintainers: rebuilds the reference data from the paper's analysis |
