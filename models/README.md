# MACE models

The machine-learned potentials behind every level of theory in the paper, one
folder per level of theory: the exact files used for the production simulations
the scores are computed from. Each was trained on the reference data produced
with the inputs in [`../electronic-structure-inputs/`](../electronic-structure-inputs/),
for water on graphene and bulk water.

All are MACE models (128 equivariant channels, two message-passing layers, a 6 Å
cutoff; Section S2 of the Supplementary Material), trained on the full dataset of
each level of theory, and saved after the second training stage
(`*_stagetwo.model`). They were run in double precision (`float64`).

| Level of theory | File |
|---|---|
| RPA/QZ | `RPA-TZ/c-h2o-RPA-n100_stagetwo.model` **+** `RPA-QZ/c-h2o-RPA-QZ-previous-RPA_stagetwo.model` (see below) |
| RPA/TZ | `RPA-TZ/c-h2o-RPA-n100_stagetwo.model` |
| HSE06-D3(0) | `HSE06-D3-0/c-h2o-HSE06-D3-0-n100_stagetwo.model` |
| B3LYP-D3(0) | `B3LYP-D3-0/c-h2o-B3LYP-D3-0-n100_stagetwo.model` |
| revPBE0-D3(0) | `revPBE0-D3-0/c-h2o-revPBE0-D3-0-n100_stagetwo.model` |
| M06-L-D3(0) | `M06L-D3-0/c-h2o-M06L-D3-0-n100_stagetwo.model` |
| r²SCAN-D4 | `r2SCAN-D4/c-h2o-r2SCAN-D4-n100_stagetwo.model` |
| r²SCAN-D3(BJ) | `r2SCAN-D3-BJ/c-h2o-r2SCAN-D3-BJ-n100_stagetwo.model` |
| r²SCAN | `r2SCAN/c-h2o-r2SCAN-n100_stagetwo.model` |
| B97M-rV | `B97M-rV/c-h2o-B97M-rV-n100_stagetwo.model` |
| revPBE-D4 | `revPBE-D4/c-h2o-revPBE-D4-n100_stagetwo.model` |
| revPBE-D3(BJ) | `revPBE-D3-BJ/c-h2o-revPBE-D3-BJ-n100_stagetwo.model` |
| revPBE-D3(0) | `revPBE-D3-0/c-h2o-revPBE-D3-0-n100_stagetwo.model` |
| revPBE-DRSLL | `revPBE-DRSLL/c-h2o-revPBE-DRSLL-n100_stagetwo.model` |
| revPBE-rVV10 | `revPBE-rVV10/c-h2o-revPBE-rVV10-n100_stagetwo.model` |
| PBE-D4 | `PBE-D4/c-h2o-PBE-D4-n100_stagetwo.model` |
| PBE-D3(BJ) | `PBE-D3-BJ/c-h2o-PBE-D3-BJ-n100_stagetwo.model` |
| PBE-D3M(BJ) | `PBE-D3m-BJ/c-h2o-PBE-D3m-BJ-n100_stagetwo.model` |
| PBE-D3(0) | `PBE-D3-0/c-h2o-PBE-D3-0-n100_stagetwo.model` |
| PBE-rVV10 | `PBE-rVV10/c-h2o-PBE-rVV10-n100_stagetwo.model` |
| BLYP-D4 | `BLYP-D4/c-h2o-BLYP-D4-n100_stagetwo.model` |
| BLYP-D3(BJ) | `BLYP-D3-BJ/c-h2o-BLYP-D3-BJ-n100_stagetwo.model` |
| BLYP-D3(0) | `BLYP-D3-0/c-h2o-BLYP-D3-0-n100_stagetwo.model` |
| optB88-vdW | `optB88-DRSLL/c-h2o-optB88-DRSLL-n100_stagetwo.model` |

`MD5SUMS` lists the checksum of every file (`md5sum -c MD5SUMS` from this folder).

## Using a model

With ASE:

```python
from mace.calculators import MACECalculator
atoms.calc = MACECalculator(
    model_paths="models/revPBE-D3-0/c-h2o-revPBE-D3-0-n100_stagetwo.model",
    device="cuda", default_dtype="float64")
```

To run the simulations of the paper with it (protocol of the Methods, written in
the format the scoring pipeline reads):

```sh
python scripts/run_simulations.py \
    --model models/revPBE-D3-0/c-h2o-revPBE-D3-0-n100_stagetwo.model --device cuda
```

The production runs also passed `enable_cueq=True` to `MACECalculator`, which
accelerates MACE on GPUs through cuEquivariance and leaves the results unchanged.
For LAMMPS, convert a model with MACE's `create_lammps_model` tool.

## RPA/QZ

RPA/QZ is RPA/TZ plus a correction. The Δ-model in `RPA-QZ/` was trained on the
difference between RPA/QZ and RPA/TZ for a small set of structures (Section S2),
and the production simulations used the **sum** of the RPA/TZ model and the
Δ-model, through ASE's `SumCalculator`. `RPA-QZ/rpa_qz.py` rebuilds that
calculator:

```python
import sys; sys.path.insert(0, "models/RPA-QZ")
from rpa_qz import make_calculator
atoms.calc = make_calculator()          # make_calculator(device="cpu") without a GPU
```

or, with the simulation driver:

```sh
PYTHONPATH=models/RPA-QZ python scripts/run_simulations.py --calculator rpa_qz:make_calculator
```

The Δ-model on its own is not a potential; use it only on top of
`RPA-TZ/c-h2o-RPA-n100_stagetwo.model`, the same file as the RPA/TZ model (the
RPA/QZ production runs used a byte-identical copy).

## Not included

PBE-DRSLL and SCAN were simulated but are left out of the paper's comparison,
and so of this folder. The force field of Section S3 is a classical potential,
not a MACE model; its parameters are given there and in
[`../benchmark_force_fields/`](../benchmark_force_fields/).
