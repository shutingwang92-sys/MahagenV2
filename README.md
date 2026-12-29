# MahagenV2

Generate molecular candidates from a pretrained SELFIES Transformer. MahagenV2 uses a graph attention variational autoencoder to represent molecules, PPO to optimize the generator, and a Mahalanobis gate to assess candidates in latent space.

## Generate your first molecules

Run these commands from the project directory with Python 3.10. The model weights, vocabulary, latent vectors and gate parameters are included. The default command runs on CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python generate.py --count 10 --output molecules.csv
```

Each row contains canonical SMILES, the generated SELFIES sequence, the gate score, and RDKit estimates of LogP and molar refractivity. A higher gate score means the molecule is closer to the reference distribution. The score does not establish chemical stability or synthetic feasibility.

For a larger sample with a CUDA-enabled PyTorch installation, run

```bash
python generate.py --device cuda --count 100 --seed 17 --output outputs/sample.csv
```

Use `--temperature` and `--top-p` to adjust sampling diversity. Their defaults are 1.25 and 0.97. Set `--max-attempts` to limit the total number of draws. If the limit is reached, the program saves the accepted molecules and exits with a nonzero status. Choose a new output path for each run.

## Use from Python

```python
from generate import generate

for smiles, selfies, score, logp, molmr in generate(count=3, seed=42):
    print(smiles, round(score, 2))
```

## Adapt the model

The [graph encoder](src/vgae_prior_GAT.py) and [Transformer](src/transformer_gen.py) define the model architecture. For a new molecular domain, use the [graph trainer](src/train_vgae_gat_ref2.py), [latent bank builder](src/make_z_bank.py) and [supervised trainer](src/train_gen_supervised.py) with your own data. The [PPO trainer](src/train_rl_ppo.py) uses the [multi-objective reward](src/reward_multiobjective.py). Run each program with `--help` for its inputs. Training with a Chemprop predictor requires a compatible predictor checkpoint and Chemprop 1.6.1.

## Molecular data

Each folder contains Gaussian input files, a Top 100 candidate table and a table of completed calculations. Match the rank within each folder to the three-digit input filename. Orbital energies and gaps are in eV. Errors are prediction minus DFT.

| Model | Inputs | Candidates | Completed |
| --- | --- | --- | ---: |
| MahagenV2 | [Gaussian](data/MahagenV2/inputs) | [Top 100](data/MahagenV2/top100.csv) | [99](data/MahagenV2/results.csv) |
| Mahagen | [Gaussian](data/Mahagen/inputs) | [Top 100](data/Mahagen/top100.csv) | [99](data/Mahagen/results.csv) |
| REINVENT4 | [Gaussian](data/REINVENT4/inputs) | [Top 100](data/REINVENT4/top100.csv) | [100](data/REINVENT4/results.csv) |
| GraphDiT | [Gaussian](data/GraphDiT/inputs) | [Top 100](data/GraphDiT/top100.csv) | [86](data/GraphDiT/results.csv) |

Run each Gaussian input in a separate directory to avoid overwriting checkpoints. For MahagenV2 rank 087, the restart input uses the checkpoint from the initial run.
