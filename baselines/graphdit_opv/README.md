# GraphDiT OPV workflow

This directory adapts `external/Graph-DiT` to the OPV dataset.

Main paths:

- training data: `${REPO_ROOT}/core/data/opv.csv`
- GraphDiT source: `${GRAPHDIT_SRC}`
- run root: `${REPO_ROOT}/baselines/graphdit_opv`

Run order:

```bash
sbatch ${REPO_ROOT}/submit_scripts/external_baselines/graphdit/submit_graphdit_train.sh
sbatch ${REPO_ROOT}/submit_scripts/external_baselines/graphdit/submit_graphdit_analyze.sh
```

The training script:

1. canonicalizes OPV SMILES;
2. writes GraphDiT data to `graphdit_opv/data/raw/OPV.csv.gz`;
3. adds `SA`, `SC`, and z-scored OPV targets;
4. trains a conditional GraphDiT model on one GPU;
5. samples molecules at the end of training.

Default conditional target:

```text
homo_z-gap_z-MolMR_z-LogP_z
```

The raw target directions are not built into GraphDiT's loss. The diffusion
model learns the conditional OPV distribution, then the generated molecules are
re-ranked with the same unified common score used for model comparison:

```text
common_score = -0.3*z(HOMO) -0.3*z(GAP) +0.3*z(MolMR) +0.2*z(LogP)
```

Important outputs:

- checkpoint:
  `graphdit_opv/runs/opv_graphdit/checkpoints/opv_graphdit/last.ckpt`
- generated SMILES:
  `graphdit_opv/outputs/graphdit_final_smiles.csv`
- generated molecules with ChemProp properties:
  `graphdit_opv/outputs/graphdit_samples_physical.csv`
- top1000/top10% figures and tables:
  `graphdit_opv/report/top2/graphdit`

Useful overrides:

```bash
N_EPOCHS=300 BATCH_SIZE=16 FINAL_SAMPLES=50000 sbatch ${REPO_ROOT}/submit_scripts/external_baselines/graphdit/submit_graphdit_train.sh
```

Current defaults are `N_EPOCHS=300`, `BATCH_SIZE=32`, `HIDDEN_SIZE=512`,
`DEPTH=6`, `NUM_HEADS=8`, `DIFFUSION_STEPS=500`, and `FINAL_SAMPLES=10000`.

The OPV GraphDiT data file has already been prepared at
`graphdit_opv/data/raw/OPV.csv.gz`. The submit scripts reuse it by default.
To rebuild it, submit with `FORCE_PREP=1`.

To sample again from an existing checkpoint:

```bash
FINAL_SAMPLES=50000 sbatch ${REPO_ROOT}/submit_scripts/external_baselines/graphdit/submit_graphdit_sample.sh
```
