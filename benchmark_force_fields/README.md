# Empirical force field, scored against every level of theory

Scores of the graphene–water force field of Carlson, Schullian, Becker and Netz
(*J. Phys. Chem. Lett.* **15**, 6325 (2024)) against the 25 levels of theory of the
paper (Section S3 of the Supplementary Material, Table S3 and Figure S15), in two
variants:

| id | water | scored on |
|---|---|---|
| `Netz-SPCE` | SPC/E, rigid (the published model) | RDF, density, orientation, friction (no VDOS/VSFG: rigid O–H bonds) |
| `Netz-SPCFw` | SPC/Fw, flexible, same C–O parameters | all six observables |

Simulated in LAMMPS with the paper's protocol (`scripts/run_simulations.py`), analysed with
`scripts/compute_observables.py` and scored with `scripts/score_method.py`. This folder holds
only the rows of those two models (`pairwise_scores.csv`, `scores_experimental.csv`) and their
display names, colours and family (`methods.json`); the paper's own matrix stays in
`benchmark_all_references/`, and the two are merged when the website data are exported:

```sh
python export_web_data.py --refs all --relative-paths \
    --from-benchmark benchmark_all_references benchmark_force_fields
python sync_inline_baseline.py
python export_curves.py --observables <observables>/Netz-SPCE <observables>/Netz-SPCFw
```
