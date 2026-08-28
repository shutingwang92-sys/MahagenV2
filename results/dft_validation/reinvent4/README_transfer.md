# REINVENT4 V2 ood-balanced raw fast-heavy35 reward-top100 Gaussian package

This package contains reward-top100 molecules from `reinvent4-V2-ablation-ood-balanced`.

Selection source: `${REPO_ROOT}/core/reinvent4_opv/outputs/reinvent4-V2-ablation-ood-balanced/all_molecules_physical_with_rdkit.csv`

Training-set exclusion source: `${REPO_ROOT}/core/data/opv.csv`

Selection rule:

1. Parse valid SMILES and canonicalize.
2. Sort by `reward` descending.
3. Remove generated-set duplicate canonical SMILES, keeping the highest-reward row.
4. Remove exact canonical SMILES overlaps with the OPV training set.
5. Keep molecules with `heavy_atoms <= 35` to reduce Gaussian wall time.
6. Take the top 100 remaining rows by `reward`.

No clean chemical filtering was applied:

- no charged atom / total charge filtering
- no radical filtering
- no SA filtering
- no single-fragment filtering

Summary:

- input rows: 9694
- generated duplicates removed: 0
- training exact overlaps removed: 0
- heavy atom cap for speed: <= 35
- selection pool after heavy atom cap: 334
- selected molecules: 100
- selected training exact overlaps: 0
- selected molecules with radical electrons: 74
- selected molecules with nonzero total charge: 0
- selected multiple-fragment molecules: 0

Gaussian charge and multiplicity are inferred from RDKit formal charge and radical electron count for each raw molecule.

Default calculation protocol in each `.gjf`:

- Geometry optimization: `PBEPBE/def2SVP EmpiricalDispersion=GD3BJ`
- Single point: `PBE1PBE/def2SVP`
- Slurm resources: `--cpus-per-task=16`, `--mem=40G`, array `1-100%5`
- PBS/qsub resources: `nodes=1:ppn=32`; the PBS script rewrites `%nprocshared=32`, `%mem=32GB`

Submit on Slurm:

```bash
cd r4-dft
sbatch submit_raw100_array.sh
```

Submit on PBS/qsub as individual jobs:

```bash
cd r4-dft
bash submit_raw100_individual_qsub.sh
```
