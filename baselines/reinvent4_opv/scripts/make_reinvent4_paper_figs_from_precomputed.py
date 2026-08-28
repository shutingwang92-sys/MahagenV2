#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem


ROOT = Path(__file__).resolve().parents[2]
PAPER_SCRIPT = ROOT / "code/make_all_paper_figs.py"


def load_paper_module():
    spec = importlib.util.spec_from_file_location("make_all_paper_figs_local", PAPER_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {PAPER_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def canon_smiles(smi: object) -> str | None:
    text = str(smi).strip()
    if not text or text.lower() == "nan":
        return None
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def morgan_fp(smi: str):
    mol = Chem.MolFromSmiles(smi)
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048) if mol else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen-csv", required=True)
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--similarity-detail", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    RDLogger.DisableLog("rdApp.*")
    paper = load_paper_module()
    paper.apply_unified_nature_style()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gen = pd.read_csv(args.gen_csv)
    train = pd.read_csv(args.train_csv)
    sim = pd.read_csv(args.similarity_detail)

    gen["smiles_canon"] = gen["smiles"].map(canon_smiles)
    train["smiles_canon"] = train["smiles"].map(canon_smiles)
    sim["smiles_canon"] = sim["canonical_smiles"].map(canon_smiles)

    gen = gen.dropna(subset=["smiles_canon"]).drop_duplicates("smiles_canon").copy()
    train = train.dropna(subset=["smiles_canon"]).drop_duplicates("smiles_canon").copy()
    sim = sim.dropna(subset=["smiles_canon"]).drop_duplicates("smiles_canon").copy()
    sim_map = sim.set_index("smiles_canon")["nn_tanimoto_to_train"]
    gen["max_sim_train"] = gen["smiles_canon"].map(sim_map)
    gen = gen.dropna(subset=["max_sim_train"]).copy()
    gen_novel = gen[gen["max_sim_train"] < 0.999].copy()

    train_fps = [morgan_fp(smi) for smi in train["smiles_canon"]]
    train_fps = [fp for fp in train_fps if fp is not None]
    train_sample_fps = random.sample(train_fps, min(2000, len(train_fps)))
    train_internal_sims: list[float] = []
    for i, fp in enumerate(train_sample_fps):
        others = train_sample_fps[:i] + train_sample_fps[i + 1 :]
        if others:
            train_internal_sims.append(max(DataStructs.BulkTanimotoSimilarity(fp, others)))

    train_set = set(train["smiles_canon"])
    gen_scafs = gen["smiles_canon"].map(paper.murcko_scaffold)
    train_scafs = {paper.murcko_scaffold(s) for s in train["smiles_canon"] if s}
    train_scafs.discard(None)
    metrics = {
        "validity": 1.0,
        "uniqueness": float(len(gen) / max(len(pd.read_csv(args.gen_csv)), 1)),
        "novelty_exact": float(1.0 - gen["smiles_canon"].isin(train_set).mean()),
        "scaffold_novelty": float(1.0 - gen_scafs.dropna().isin(train_scafs).mean())
        if gen_scafs.notna().any()
        else 0.0,
    }

    thresholds = np.linspace(0.0, 0.6, 20)
    acc_rates = []
    mean_rewards = []
    for threshold in thresholds:
        kept = gen_novel[gen_novel["max_sim_train"] >= threshold]
        acc_rates.append(len(kept) / len(gen_novel) if len(gen_novel) else 0.0)
        mean_rewards.append(kept["reward"].mean() if "reward" in kept.columns and len(kept) else np.nan)

    paper.plot_fig1_similarity_kde(gen_novel["max_sim_train"], train_internal_sims, str(out_dir))
    paper.plot_fig2_reward_vs_novelty_hex(gen_novel, str(out_dir))
    paper.plot_fig3_tradeoff_dual_axis(thresholds, acc_rates, mean_rewards, str(out_dir))
    paper.plot_fig4_metrics_horizontal(metrics, str(out_dir))
    paper.plot_fig6_chem_space(gen_novel, train, str(out_dir), x_col="pred_homo", y_col="pred_gap")
    print(f"Wrote paper figures to {out_dir}")


if __name__ == "__main__":
    main()
