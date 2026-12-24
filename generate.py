"""Generate unique molecules with the pretrained MahagenV2 model."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import selfies
import torch
from rdkit import Chem
from rdkit.Chem import Crippen

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from train_rl_ppo import rollout_with_logprobs
from transformer_gen import StackAugmentedRNN
from z_generator_stub import load_vgae_model


class Vocabulary:
    def __init__(self, path):
        self.all_characters = json.loads(path.read_text())
        self.index = {token: i for i, token in enumerate(self.all_characters)}

    def char_tensor(self, token):
        return torch.tensor([self.index[token]], dtype=torch.long)


@torch.no_grad()
def generate(count, seed=42, device="cpu", max_attempts=None,
             temperature=1.25, top_p=0.97, models=ROOT / "models"):
    """Return canonical SMILES and descriptors for candidates passing the gate."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(device)
    vocab = Vocabulary(models / "vocab.json")
    size = len(vocab.all_characters)
    model = StackAugmentedRNN(size, 256, size, cond_dim=64, use_cuda=device.type == "cuda")
    model.load_state_dict(torch.load(models / "generator.pt", weights_only=True, map_location="cpu"))
    model.to(device).eval()
    encoder = load_vgae_model(str(models / "encoder.pt"), device)
    bank = np.load(models / "z_bank.npy", mmap_mode="r")
    with np.load(models / "gate_stats.npz") as stats:
        mean, precision = stats["mu"].astype(np.float32), stats["Si"]
        threshold = float(stats["s_thr"])
    results = {}
    for _ in range(max_attempts if max_attempts is not None else count * 400):
        z = torch.tensor(bank[rng.integers(len(bank))], dtype=torch.float32, device=device)
        model.set_condition(z[None, :], scale=2.2)
        seq = rollout_with_logprobs(
            model, vocab, max_len=80, device=device, top_p=top_p, temperature=temperature,
            eos_bias=0.75, min_len=34, no_repeat_ngram=3, repeat_penalty=1.3,
            track_grad=False,
        )[0].strip("<>")
        try:
            smiles = selfies.decoder(seq)
        except selfies.DecoderError:
            continue
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            continue
        if len(Chem.GetMolFrags(mol)) != 1 or any(
            a.GetFormalCharge() or a.GetNumRadicalElectrons() for a in mol.GetAtoms()
        ):
            continue
        key = Chem.MolToSmiles(mol)
        if key in results:
            continue
        embedding = encoder.encode_smiles(smiles)
        if embedding is None:
            continue
        delta = embedding - mean
        score = -0.5 * float(delta @ precision @ delta)
        if np.isfinite(score) and score >= threshold:
            results[key] = (key, seq, score, Crippen.MolLogP(mol), Crippen.MolMR(mol))
            if len(results) == count:
                break
    return list(results.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=1.25)
    parser.add_argument("--top-p", type=float, default=0.97)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--max-attempts", type=int, help="Default is 400 times count")
    parser.add_argument("--output", type=Path, default=Path("molecules.csv"))
    args = parser.parse_args()
    if args.count < 1 or (args.max_attempts is not None and args.max_attempts < 1):
        parser.error("Count and attempt limit must be positive")
    if not 0 < args.top_p <= 1 or not 0 < args.temperature < float("inf"):
        parser.error("Use 0 < top-p <= 1 and a positive finite temperature")
    if args.output.exists():
        parser.error("Output already exists. Choose a new --output path.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    if args.device == "cpu":
        torch.set_num_threads(1)
    rows = generate(args.count, args.seed, args.device, args.max_attempts, args.temperature, args.top_p)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["smiles", "selfies", "gate_score", "rdkit_logp", "rdkit_molmr"])
        writer.writerows(rows)
    print(f"Saved {len(rows)} of {args.count} requested molecules to {args.output}")
    if len(rows) < args.count:
        raise SystemExit("Sampling limit reached. Increase --max-attempts for more candidates.")


if __name__ == "__main__":
    main()
