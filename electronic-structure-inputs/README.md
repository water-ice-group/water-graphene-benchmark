# Electronic-structure inputs

The CP2K inputs that produced the reference energies and forces behind every
model in [`../models/`](../models/), one folder per level of theory. Each folder
holds the input(s) of one representative training structure together with that
structure (`input.xyz`, or `init.xyz` for RPA), so it runs as it is (see
[Running them](#running-them)). All structures of a dataset share these settings;
only the cell (`ABC`) and the coordinates change from one structure to the next.

All calculations used **CP2K 2023.2**. Sections S1 and S2 of the Supplementary
Material describe the settings and how the datasets were built.

## Contents

| Level of theory | Folder | Inputs | Notes |
|---|---|---|---|
| RPA/QZ | `RPA/RPA-QZ/` | `QZ/{PBE-base,RPA}.inp`, `TZ/{PBE-base,RPA}.inp` | the QZ–TZ pairs behind the Δ-model: the same structure at QZ and at TZ |
| RPA/TZ | `RPA/RPA-TZ/` | `PBE-base.inp`, `RPA.inp` | |
| HSE06-D3(0) | `hybrid/HSE06-D3-0/` | `hse06-{first,second,third}.inp` | ADMM; three stages, see below |
| B3LYP-D3(0) | `hybrid/B3LYP-D3-0/` | `b3lyp-{first,second,third}.inp` | ADMM; three stages |
| revPBE0-D3(0) | `hybrid/revPBE0-D3-0/` | `rev-{first,second,third}.inp` | ADMM; three stages |
| M06-L-D3(0) | `meta-GGA/M06L-D3-0/` | `M06L-D3-0.inp` | |
| r²SCAN-D4 | `meta-GGA/r2SCAN-D4/` | `r2SCAN-D4.inp` | **D4 added afterwards**, see below |
| r²SCAN-D3(BJ) | `meta-GGA/r2SCAN-D3-BJ/` | `r2SCAN-D3-BJ.inp` | |
| r²SCAN | `meta-GGA/r2SCAN/` | `r2SCAN.inp` | |
| B97M-rV | `meta-GGA/B97M-rV/` | `B97M-rV.inp` | functional-specific basis and pseudopotentials (`data-files/`) |
| revPBE-D4 | `GGA/revPBE-D4/` | `revPBE-D4.inp` | **D4 added afterwards** |
| revPBE-D3(BJ) | `GGA/revPBE-D3-BJ/` | `revPBE-D3-BJ.inp` | |
| revPBE-D3(0) | `GGA/revPBE-D3-0/` | `revPBE-D3-0.inp` | |
| revPBE-DRSLL | `GGA/revPBE-DRSLL/` | `revPBE-DRSLL.inp` | |
| revPBE-rVV10 | `GGA/revPBE-rVV10/` | `revPBE-rVV10.inp` | |
| PBE-D4 | `GGA/PBE-D4/` | `PBE-D4.inp` | **D4 added afterwards** |
| PBE-D3(BJ) | `GGA/PBE-D3-BJ/` | `PBE-D3-BJ.inp` | |
| PBE-D3M(BJ) | `GGA/PBE-D3m-BJ/` | `PBE-D3m-BJ.inp` | refitted damping parameters set in the input |
| PBE-D3(0) | `GGA/PBE-D3-0/` | `PBE-D3-0.inp` | |
| PBE-rVV10 | `GGA/PBE-rVV10/` | `PBE-rVV10.inp` | |
| BLYP-D4 | `GGA/BLYP-D4/` | `BLYP-D4.inp` | **D4 added afterwards** |
| BLYP-D3(BJ) | `GGA/BLYP-D3-BJ/` | `BLYP-D3-BJ.inp` | |
| BLYP-D3(0) | `GGA/BLYP-D3-0/` | `BLYP-D3-0.inp` | |
| optB88-vdW | `GGA/optB88-DRSLL/` | `optB88-DRSLL.inp` | |

`data-files/` holds the three data files that are not part of CP2K's own `data/`
directory: `BASIS_RPA_cc` (the correlation-consistent orbital and RI basis sets
of the RPA calculations) and the B97M-rV basis and pseudopotentials. `D4/` holds
the script that added the D4 correction.

## How the calculations run

**DFT (GGAs, meta-GGAs).** One single-point evaluation per structure, written as
an MD run of zero steps (`RUN_TYPE MD`, `STEPS 0`), so that the forces are printed
to `traj.xyz`. H and O use TZV2P GTH basis sets and C DZVP-MOLOPT-SR, all with GTH
pseudopotentials, and a 1050 Ry plane-wave cutoff; B97M-rV uses the basis sets and
pseudopotentials optimised for it (Li et al., *J. Phys. Chem. Lett.* **12**, 10304
(2021)).

**Hybrids.** Three stages per structure, each restarting from the wavefunction of
the one before:

1. `*-first.inp`: a loosely converged GGA calculation (BLYP-D3 for B3LYP, revPBE-D3
   for revPBE0 and HSE06) from an atomic guess;
2. `*-second.inp`: the same GGA, tightly converged;
3. `*-third.inp`: the hybrid itself, with ADMM, which gives the energies and forces
   in the training data.

**RPA.** Two stages per structure: `PBE-base.inp` converges the PBE wavefunction,
and `RPA.inp` computes the RI-RPA correlation energy and forces on top of it
(PBE orbitals, exact exchange with a truncated Coulomb operator, 20 minimax
quadrature points), with correlation-consistent basis sets and matching RI
auxiliary sets from `data-files/BASIS_RPA_cc`: `cc-TZ`/`RI-cc-TZ` for RPA/TZ,
`cc-QZ`/`RI-cc-QZ` for RPA/QZ, and `ccGRB-T-q4` for carbon in both.

**RPA/QZ.** QZ calculations were run only for a small set of structures. For each
of them, the identical structure was recomputed at TZ, and a Δ-model was trained
on the QZ–TZ difference and added to the RPA/TZ model (Section S2 and
[`../models/`](../models/)). `RPA-QZ/QZ/` and `RPA-QZ/TZ/` contain one such pair,
with the same structure. The two inputs differ only in the basis sets (and a
memory setting). These structures are smaller than the main RPA/TZ ones, so the
truncation radius of the exchange is 4.2 Å rather than 4.9 Å, to stay within half
the cell.

**D4.** BLYP-D4, PBE-D4, revPBE-D4 and r²SCAN-D4 were computed in CP2K
**without** dispersion (their inputs keep the `DFTD4`
block commented out). The D4 energy and forces were then added to every training
structure with the `dftd4` package through its ASE calculator, using
`D4/add_d4_dispersion.py` (`DFTD4(method=<functional>, damping="zero",
xc=<functional>, cutoff=15 Å)`). That script is the one that was used.

## Running them

```sh
cd GGA/revPBE-D3-0
cp2k.psmp -i revPBE-D3-0.inp -o revPBE-D3-0.out
```

The standard data files (`BASIS_MOLOPT`, `GTH_BASIS_SETS`, `POTENTIAL`,
`BASIS_ADMM`, `BASIS_ADMM_UZH`, `BASIS_ccGRB_UZH`, `BASIS_MOLOPT_UCL`, `dftd3.dat`,
`vdW_kernel_table.dat`, `rVV10_kernel_table.dat`, `t_c_g.dat`) come with CP2K. For
B97M-rV and RPA, copy the files they name from `data-files/` into the run directory
(or give their paths). In the original runs those files were read from absolute
paths on the cluster. Those lines are kept as comments (`# as run: ...`) and the
active lines now give the file names shipped here; that is the only change made
to the inputs.

## Provenance

The inputs are those of the first generation of training structures (structure
`00000`), except r²SCAN-D4, which only has second-generation inputs. Inputs of
the second generation have the same settings; they differ only cosmetically
(project names, commented lines, and, for RPA, FFT performance flags). The RPA
basis file was checked against the basis sets CP2K printed in the RPA outputs:
every exponent of every orbital and RI basis set matches.
