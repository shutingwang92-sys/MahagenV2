# RL25 clean top100 Gaussian package

This package contains RL25 Mahalanobis clean neutral singlet top100 molecules for Gaussian validation on another cluster.

Source run: `ckpts/rl_25_maha_property_quantity`

Source CSV in this package: `data/source_all_molecules_dedup.csv`

Selection rule:

1. Sort RL25 `all_molecules_dedup.csv` by `reward` descending.
2. Canonicalize and remove self duplicates.
3. Remove molecules present in the OPV training set.
4. Keep only single-fragment, neutral, no charged atom, no radical, no disallowed explicit heavy-H molecules.
5. Take clean ranks 1-100.

Task directory names use clean rank, for example `tasks/task_001` is clean rank 1.

DFT settings are aligned with GraphDiT and REINVENT4 validation:

- Geometry optimization: `PBEPBE/def2SVP EmpiricalDispersion=GD3BJ`
- Single point: `PBE1PBE/def2SVP`
- SCF: `XQC,MaxCycle=256`
- Default Gaussian resources in inputs: `%nprocshared=32`, `%mem=32GB`
- Charge/multiplicity: `0 1`

Files:

- `selected_clean_top100.csv`: selected RL25 clean top100 rows.
- `screening_summary.csv`: clean filtering summary.
- `package_summary.csv`: package-level metadata.
- `gaussian_input_files.txt`: list of Gaussian input files.
- `tasks/task_*/gaussian.gjf`: Gaussian inputs.
- `tasks/task_*/metadata.csv`: one-row metadata for each task.

Slurm submission:

```bash
cd rl25-dft
sbatch submit_rl25_clean100_array.sh
```

PBS/qsub individual submission:

```bash
cd rl25-dft
bash submit_rl25_clean100_individual_qsub.sh
```

Optional resource overrides for PBS/qsub:

```bash
MEM=40GB NprocShared=32 bash submit_rl25_clean100_individual_qsub.sh
```

Optional Gaussian path overrides:

```bash
G16ROOT=/path/to/gaussian bash submit_rl25_clean100_individual_qsub.sh
GAUSS_EXEDIR=/path/to/g16 bash submit_rl25_clean100_individual_qsub.sh
```

After jobs finish, copy the whole `rl25-dft` directory back to the original cluster for parsing, plots, and error metrics.
