# Original-framework clean top100 Gaussian package

This portable package contains the original framework's top100 molecules selected with exactly the same clean criterion used for the final Mahalanobis model's Gaussian validation.

## Final collected result

The final statistics use 99 of the 100 planned molecules. Tasks 1-35 and
37-100 completed both linked Gaussian calculations and yielded parseable PBE0
frontier orbitals; task 36 remained incomplete and was excluded. The resulting
errors are:

| Property | n | MAE (eV) | MSE (eV²) | RMSE (eV) |
|---|---:|---:|---:|---:|
| HOMO | 99 | 0.431600 | 0.244427 | 0.494396 |
| HOMO-LUMO gap | 99 | 0.578063 | 0.482719 | 0.694780 |

## Candidate criterion

1. Require `SA < 5` in the archived candidate table.
2. Sort by archived `reward` in descending order.
3. Canonicalize isomeric SMILES and remove generated duplicates, retaining the highest-reward row.
4. Remove exact canonical-SMILES overlaps with the OE62 training set.
5. Retain single-fragment, neutral molecules with no charged atoms, radicals, or disallowed explicit heavy-atom hydrogen notation.
6. Take clean ranks 1-100.

The package contains 100 unique, OE62-novel, neutral singlet inputs. `tasks/task_001` corresponds to `clean_rank=1` in `selected_clean_top100.csv`.

## Gaussian protocol

- Geometry optimization: `#p opt PBEPBE/def2SVP EmpiricalDispersion=GD3BJ SCF=(XQC,MaxCycle=256)`
- Frontier-orbital single point: `#p PBE1PBE/def2SVP geom=check guess=read SCF=(XQC,MaxCycle=256)`
- Charge and multiplicity: `0 1`
- Default resources per task: `%nprocshared=32`, `%mem=32GB`
- Slurm concurrency: five array tasks
- Initial conformer: RDKit ETKDGv3 with seed 42, followed by UFF optimization

## Run on Slurm

```bash
tar -xzf original-framework-dft.tar.gz
cd original-framework-dft
sbatch submit_original_framework_array.sh
```

The script defaults to account `users` and partition `cu`. Change only those two `#SBATCH` lines if the destination cluster uses different names. Gaussian can be configured with `GAUSSIAN_MODULE`, `G16ROOT`, or `GAUSS_EXEDIR`.

## Run on PBS/qsub

```bash
cd original-framework-dft
bash submit_original_framework_individual_qsub.sh
```

The PBS wrapper defaults to `/opt/g16`. Override it when necessary, for example:

```bash
G16ROOT=/path/to/gaussian bash submit_original_framework_individual_qsub.sh
```

## Check and collect results

This command is dependency-free and can be run repeatedly while jobs are active:

```bash
python3 collect_gaussian_results.py
```

It writes `gaussian_status.csv`; when completed logs exist, it also writes `gaussian_dft_completed.csv` and `gaussian_dft_metrics.csv`. A task is complete only when both linked Gaussian jobs terminated normally and the final PBE0 frontier orbitals were parsed.

After calculation, transfer the entire extracted directory back for final parity plots and analysis.
