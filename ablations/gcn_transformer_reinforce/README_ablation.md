# GCN+Transformer+REINFORCE

This directory is an ablation variant generated from the branch_OPV layout.

- Graph encoder: GCN VGAE
- Sequence generator: Transformer generator
- RL algorithm: REINFORCE
- Launcher: `gpu_ablation.sh`

Large checkpoints were not duplicated. The launcher references the existing
pretrained generator, VGAE stats, and Chemprop predictor paths under
`${REPO_ROOT}`.

- Pretrain launcher: `gpu_pretrain.sh` (also mirrored as `gpu_vgae_and_rnn.sh`)
- RL launcher: `gpu_ablation.sh`
- Seed: `42` by default in both launchers

Run `gpu_pretrain.sh` before `gpu_ablation.sh` when training the full seed-42 pipeline from scratch.
