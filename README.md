# GAT-Trans-PPO Reproducibility Archive

This repository provides the code and Slurm submission scripts used in this
study. To keep the public archive concise, only the final result set from each
experimental track is included.

## Study Design

All configurations use the same Chemprop property predictor. The molecular
generator and reinforcement-learning components are organized as follows:

| Category | Model or setting | Archive location |
|---|---|---|
| Original framework | GCN + RNN + REINFORCE + Chemprop (original run: `gpu_rl_vgae_soft_congen_18`) | `results/model_comparison/original_gcn_rnn_reinforce_chemprop/` |
| Full model | GAT + Transformer + PPO + Chemprop with a Mahalanobis gate level of 0.7 | `results/model_comparison/full_gat_transformer_ppo_chemprop/` |
| Ablation 1 | GAT + RNN + REINFORCE | `results/ablation/gat_rnn_reinforce/` |
| Ablation 2 | GCN + Transformer + REINFORCE | `results/ablation/gcn_transformer_reinforce/` |
| Ablation 3 | GCN + RNN + PPO | `results/ablation/gcn_rnn_ppo/` |
| External baseline | REINVENT4 | `results/external_baselines/reinvent4/` |
| External baseline | GraphDiT | `results/external_baselines/graphdit/` |

The full model includes three final runs with random seeds 42, 515, and 702.
Seeds 515 and 702 were used to assess robustness across random seeds.

## Mahalanobis-Gate Sensitivity

The sensitivity-analysis results are stored in
`results/mahalanobis_sensitivity/`:

- `gate_0.6/`: run `rl_30_maha_property_quantity_gate06`, configured with
  `gate_tighten_q=0.4`.
- `gate_0.7/`: selected final run `rl_25_maha_property_quantity`, configured
  with `gate_tighten_q=0.3`.
- `gate_0.8/`: run `rl_31_maha_property_quantity_gate08`, configured with
  `gate_tighten_q=0.2`.

Here, 0.6, 0.7, and 0.8 denote the retained gate coverage. Therefore,
`coverage = 1 - gate_tighten_q`.

## DFT Reference Calculations

`results/dft_validation/` contains only the final summary tables, status
tables, completed-molecule tables, and figures. Gaussian temporary files,
scratch data, per-task logs, and intermediate calculation directories are not
included.

- `full_model/`: the full-model `rl_25` results.
- `original_model/`: the Top-100 Gaussian DFT calculations rerun after
  candidate reselection for the original `gpu_rl_vgae_soft_congen_18`
  framework. The final statistics use the 99 of 100 molecules that completed
  successfully and produced parseable outputs.
- `reinvent4/`: the REINVENT4 results.
- `graphdit/`: the GraphDiT results.

## GraphDiT Source and Checkpoint

The GraphDiT external baseline was adapted to the OPV dataset from the public
[Graph-DiT](https://github.com/liugangcode/Graph-DiT) implementation by Liu
et al. The associated paper is
[Graph Diffusion Transformers for Multi-Conditional Molecular Generation](https://arxiv.org/abs/2401.13858).

By default, the upstream source should be downloaded to
`external/Graph-DiT/`; this directory is excluded from the repository. The
OPV data-preparation, training, sampling, and analysis scripts developed for
this study are located in `baselines/graphdit_opv/` and
`submit_scripts/external_baselines/graphdit/`.

The final OPV GraphDiT checkpoint produced in this study was originally
archived at:

```text
results/external_baselines/graphdit/final_run/checkpoints/opv_graphdit/last.ckpt
```

The checkpoint is approximately 530 MB and is not included in the GitHub
repository. It can be regenerated from the upstream source and this project's
configuration with `baselines/graphdit_opv/submit_graphdit_train.sh` or
`baselines/graphdit_opv/submit_graphdit_pipeline.sh`. The final generated
molecules, statistical tables, figures, and DFT reference summaries remain
available in `results/external_baselines/graphdit/` and
`results/dft_validation/graphdit/`.

## Repository Layout

- `core/`: full-model training, reward, generation, and analysis code. The
  supported submission entry points are collected under `submit_scripts/`.
- `ablations/`: code, documentation, and submission scripts for the three
  ablation models.
- `baselines/`: adaptation configurations, data-preparation code, and
  analysis code for REINVENT4 and GraphDiT.
- `external/`: default local download locations for REINVENT4 and Graph-DiT;
  excluded through `.gitignore`.
- `submit_scripts/`: organized copies of the full-model, ablation, external
  baseline, and DFT submission scripts.
- `assets/`: local asset layout. Large model weights are excluded through
  `.gitignore` and must be downloaded separately or regenerated.
- `results/`: final results used in the manuscript.
- `SOURCE_MAP.tsv` and `MANIFEST.txt`: local archival records that are not
  uploaded because they contain source-server information.

## Result-Retention Policy

For each RL experiment, the local archival policy retains:

- `final_rl_step_*.pt`;
- `run_config.json`, `gate_stats.npz`, and `rl_log.csv`;
- the final `samples.selfies` and `offline_pulses.selfies`; and
- the final CSV files, statistical tables, and figures under `outputs/`.

Intermediate `rl_step_*.pt` checkpoints are excluded from the local archive,
and the public GitHub version additionally excludes all large weights.
GraphDiT retains its Hydra configuration, final SMILES, and final analysis
outputs. Its `data/processed/` directory can be regenerated with the provided
data-preparation workflow.

## Portable Paths and Job Submission

The public version does not depend on absolute paths from the original server.
All Slurm scripts read `REPO_ROOT` from the repository root, and shared path
definitions are provided in `scripts/common_env.sh`.

A typical full-model submission is:

```bash
cd /path/to/GAT-Trans-PPO
export REPO_ROOT="$PWD"
# Set this only if conda is not available on PATH:
export CONDA_ROOT=/path/to/miniconda3
sbatch submit_scripts/full_model/gpu_rl_25_maha_property_quantity.sh
```

The default path mappings below can be overridden with environment variables
of the same names:

- `CORE_ROOT=$REPO_ROOT/core`
- `DATA_ROOT=$CORE_ROOT/data`
- `FULL_ASSET_ROOT=$REPO_ROOT/assets/full_model`
- `SHARED_PREDICTOR_ROOT=$REPO_ROOT/assets/shared_predictor`
- `DFT_ROOT=$REPO_ROOT/work/dft_validation`
- `REINVENT4_SRC=$REPO_ROOT/external/REINVENT4`
- `GRAPHDIT_SRC=$REPO_ROOT/external/Graph-DiT`

If third-party source code, data, weights, or Gaussian working directories are
stored elsewhere, export the corresponding variables before submission. The
REINVENT4 and GraphDiT upstream source trees do not need to be copied into this
repository; set `REINVENT4_SRC` and `GRAPHDIT_SRC` to their local download
locations.

The formally supported Slurm entry points are under `submit_scripts/`.
Historical submission scripts left under `core/` on the original server are
excluded through `.gitignore` to prevent accidental use. DFT jobs additionally
require `GAUSSIAN_ROOT`, for example:

```bash
export GAUSSIAN_ROOT=/path/to/gaussian/root
```

Create the core model environment with:

```bash
conda env create -f environment.yml
```

`environment.yml` records the core dependency versions used in this study.
Install REINVENT4 and GraphDiT according to their respective upstream
instructions, and use the environment variables above to point to their source
directories.

## License

Code in this repository that is original to, and licensable by, the project
authors is released under the [MIT License](LICENSE).

REINVENT4, GraphDiT, Chemprop, and all other third-party projects, packages,
data, and models remain subject to their respective upstream licenses and terms
of use. This repository's MIT License does not change the ownership or license
terms of third-party materials. Consult the corresponding upstream licenses
before use.
