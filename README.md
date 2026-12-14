# Multi-Observable Scoring Framework

Interactive companion to *How Good Is DFT for Solid-Liquid Interfaces? A Comparison With the Random-Phase Approximation for Water on Graphene.* by Xavier R. Advincula, Yair Litman, Jiuyang Shi, Flaviano Della Pia, Christoph Schran, and Angelos Michaelides.

**[Open the interactive framework →](https://water-ice-group.github.io/water-graphene-benchmark/)**

> [!IMPORTANT]
> **Score your own model.** Everything needed is in [`scripts/`](scripts/). Give it any model (a machine-learned potential, a force field, another functional) and it:
> 1. **runs the simulations** with the paper's protocol and starting structures. This uses an ASE driver that takes a MACE model or any ASE calculator, and writes the trajectories in exactly the form the analysis needs (positions, momenta and forces, every 1 fs at the interface);
> 2. **computes the six observables** from those trajectories (or from trajectories you already have, one `.xyz` file per replica);
> 3. **scores them** against RPA/QZ and every level of theory in the paper, and can add your model to this website.
>
> **Start with [`scripts/README.md`](scripts/README.md).**
>
> ```sh
> pip install -r scripts/requirements.txt "ase>=3.23" mace-torch
> python scripts/run_simulations.py --model my_model.model --device cuda      # or --calculator mymodule:make_calculator
> python scripts/compute_observables.py --name MyModel --frozen sims/frozen/run-*/prod.xyz \
>     --flexible sims/flexible/run-*/prod.xyz --bulk sims/bulk/run-*/prod.xyz --dt 1 --bulk-dt 4
> python scripts/score_method.py observables/MyModel
> ```

> [!NOTE]
> **The paper's models and reference calculations are here too.**
> - [`models/`](models/): the MACE potential of every level of theory in the paper (RPA/QZ, RPA/TZ and the 22 DFT functionals), the exact files used for the production simulations, with how to run them (RPA/QZ is the RPA/TZ model plus a Δ-model).
> - [`electronic-structure-inputs/`](electronic-structure-inputs/): the CP2K inputs that produced their training data, one folder per level of theory, with the non-standard basis-set and pseudopotential files and the script that added the D4 corrections.
>
> So any of the paper's simulations can be rerun with `scripts/run_simulations.py --model models/<level>/...`, and any training set can be extended at the same level of theory.

## What this is

The paper assesses a broad set of DFT exchange-correlation (XC) approximations against the random-phase approximation (RPA) at the graphene–water interface. Machine-learned potentials trained at each level of theory make the long simulations needed for interfacial structure, wetting, friction and vibrational sum-frequency generation (VSFG) affordable. Each functional's agreement with RPA is summarised by six observable-level scores:

| structure | dynamics |
|---|---|
| radial distribution functions (RDF) | vibrational density of states (VDOS) |
| density profiles | VSFG spectra |
| orientational order | friction |

The scores are averaged into structure, dynamics and overall scores.

The website reproduces **Figures 4B, 4C, 4D and S12** of the manuscript, and lets you:

- **reweight the six observables**, individually or with presets, and see every score update;
- **change the reference.** RPA/QZ is the default, but any of the 24 levels of theory can play the reference. So can experiment, which scores the VSFG spectra alone, against the HD-VSFG measurements of Wang et al., *Angew. Chem. Int. Ed.* **63**, e202319503 (2024).

## How a score is computed

Every observable uses the same measure of agreement, the symmetric norm of Eq. S11. For a profile or a spectrum it runs over the whole curve,

    d = 1 - Σ|a - b| / Σ(|a| + |b|)

and for a single number (the wetting proxy ρ₂/ρ₁, a VSFG peak position, the static friction ⟨F²⟩) it is the same expression on one pair of values,

    d = 1 - |a - b| / (|a| + |b|)

It lies between 0 and 1 (1 = identical) and treats both arguments the same way. So every observable is on one scale, and swapping which level of theory is the reference does not change the size of a disagreement. The full definitions are in Section S5 of the Supplementary Material.

## Run the website locally

```sh
python -m http.server        # then open http://localhost:8000
```

Opening `index.html` straight from disk also works, but only with RPA/QZ as the reference and without the curves in the Observable Explorer: browsers do not let a `file://` page load anything from `data/`.

## What is in this repository

| | |
|---|---|
| `index.html` | the whole page (markup, styles and logic), with the RPA/QZ scores built in |
| `data/` | one `scores_<reference>.json` per reference, plus `manifest.json`; `data/curves/` holds the curves the Observable Explorer draws, one file per level of theory |
| `scripts/` | **the pipeline for scoring a new model**: an ASE driver that runs the paper's simulations with it, the analysis of its trajectories, and the paper's reduced observables to score against ([`scripts/README.md`](scripts/README.md)) |
| `benchmark_all_references.py` | the scoring itself: every level of theory against every other one |
| `benchmark_all_references/` | its output, the score matrix the website is built from |
| `models/` | the MACE potentials of all 24 levels of theory, as used in the paper ([`models/README.md`](models/README.md)) |
| `electronic-structure-inputs/` | the CP2K inputs behind their training data ([`electronic-structure-inputs/README.md`](electronic-structure-inputs/README.md)) |
| `benchmark_force_fields/` | the scores of the empirical force field of Section S3 (rigid SPC/E and flexible SPC/Fw water), merged into the website data on export |
| `export_web_data.py` | turns that matrix into `data/` |
| `sync_inline_baseline.py` | keeps the RPA/QZ scores built into `index.html` in step with `data/` |
| `export_curves.py` | writes `data/curves/` from the reduced observables in `scripts/reference_data/` |

## Rebuilding the website data

**From the committed score matrices** (standard library only):

```sh
python export_web_data.py --refs all --relative-paths \
    --from-benchmark benchmark_all_references benchmark_force_fields
python sync_inline_baseline.py
```

Leave out `benchmark_force_fields` to build the page without the force field.

The second step is required. `index.html` carries its own copy of the RPA/QZ scores, so the page works opened from disk, and it never re-reads `data/scores_RPA-QZ.json`. Exporting without syncing would leave the default view showing old numbers. `python sync_inline_baseline.py --check` reports whether the two agree, without changing anything. Run it before publishing.

**After changing the scoring.** The scores can be recomputed without the raw simulations: `scripts/reference_data/reference_observables.npz` holds the reduced observables of every level of theory, which is all the scoring reads. Edit `benchmark_all_references.py`, then:

```sh
python scripts/validation/check_bundle.py --write   # recompute benchmark_all_references/*.csv
python export_web_data.py --refs all --relative-paths \
    --from-benchmark benchmark_all_references benchmark_force_fields
python sync_inline_baseline.py
python export_curves.py                             # only if the curve preparation changed
```

Without `--write`, `check_bundle.py` only checks that the bundle reproduces the committed matrix (it takes about 10 s).

**With a new model on the page.** See step 4 of [`scripts/README.md`](scripts/README.md).

The analysed trajectories behind the paper are far too large to publish here. They can be provided upon reasonable request.
