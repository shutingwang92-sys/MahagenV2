# REINVENT4 OPV workflow

Paths are configured for:

- training data: `${REPO_ROOT}/core/data/opv.csv`
- Chemprop model: `${SHARED_PREDICTOR_ROOT}/chemprop_DPER0_cv5_new_6_seed42/fold_0/model_0`
- run root: `${REPO_ROOT}/baselines/reinvent4_opv`

Run order:

```bash
sbatch ${REPO_ROOT}/submit_scripts/external_baselines/reinvent4/submit_reinvent4_all.sh
```

Or run the phases separately:

```bash
sbatch ${REPO_ROOT}/submit_scripts/external_baselines/reinvent4/submit_reinvent4_tl.sh
sbatch ${REPO_ROOT}/submit_scripts/external_baselines/reinvent4/submit_reinvent4_rl.sh
sbatch ${REPO_ROOT}/submit_scripts/external_baselines/reinvent4/submit_reinvent4_sample.sh
sbatch ${REPO_ROOT}/submit_scripts/external_baselines/reinvent4/submit_reinvent4_analyze.sh
```

The TL job prepares canonical SMILES, creates an empty REINVENT model from the
OPV vocabulary, then trains `models/opv_tl_prior.model`.

The OPV SMILES are RDKit-canonicalized first and REINVENT standardization is
disabled during model creation/TL, because the default REINVENT standardizer
filters out many OPV-relevant B/P/Si/I/Se-containing molecules.

The RL job optimizes the TL prior with the unified four-property directions used
in this study:

- HOMO: minimize
- GAP: minimize
- MolMR: maximize
- LogP: maximize

The weights are `0.30, 0.30, 0.30, 0.20`. REINVENT4 scores must be in `[0, 1]`,
so each Chemprop prediction is converted with sigmoid/reverse-sigmoid
desirability transforms before weighted averaging.

The submit scripts put the local REINVENT4 source tree first on `PYTHONPATH`,
so the local Chemprop compatibility patch in
`external/REINVENT4/reinvent_plugins/components/comp_chemprop.py` is used.
They also put `reinvent4_opv/python_compat` first on `PYTHONPATH`; this supplies
`pkg_resources`, patches `torch.load(weights_only=False)`, and points `chemprop`
to the same Chemprop 1.6.1 package used by the existing OPV predictor.

After sampling, `submit_reinvent4_analyze.sh` predicts HOMO/GAP/MolMR/LogP for
the sampled molecules with the existing OPV Chemprop model, then uses the same
unified training-set z-score common score:

`common_score = -0.3*z(HOMO) -0.3*z(GAP) +0.3*z(MolMR) +0.2*z(LogP)`.

It writes:

- predicted molecule table:
  `reinvent4_opv/outputs/reinvent4_rl_samples_physical.csv`
- top1000/top10% figures and tables:
  `${REPO_ROOT}/baselines/reinvent4_opv/report/top2/reinvent4`
