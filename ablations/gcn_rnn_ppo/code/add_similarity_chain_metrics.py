#!/usr/bin/env python3
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")


ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = ROOT / "data/opv.csv"
TOPK_DIR = ROOT / "reports/rl_11_12_top500_1000_scaffold_group_report_csv"
TOPPCT_DIR = ROOT / "reports/rl_11_12_top10pct_scaffold_group_report_csv"
OUT_DETAIL = ROOT / "reports/rl_11_12_similarity_length_chain_details.csv"
OUT_SUMMARY = ROOT / "reports/rl_11_12_similarity_length_chain_summary.csv"


def canonicalize_smiles(text: object) -> Optional[str]:
    smi = str(text).strip()
    if not smi or smi.lower() == "nan":
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def mol_from_smiles(text: object) -> Optional[Chem.Mol]:
    smi = str(text).strip()
    if not smi or smi.lower() == "nan":
        return None
    return Chem.MolFromSmiles(smi)


def morgan_fp(mol: Optional[Chem.Mol], radius: int = 2, nbits: int = 2048):
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)


def longest_acyclic_carbon_chain_len(mol: Optional[Chem.Mol]) -> int:
    if mol is None:
        return 0
    carbon_atoms = {
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() == 6 and not atom.IsInRing()
    }
    if not carbon_atoms:
        return 0

    adjacency: dict[int, list[int]] = {idx: [] for idx in carbon_atoms}
    for bond in mol.GetBonds():
        a = bond.GetBeginAtomIdx()
        b = bond.GetEndAtomIdx()
        if a in carbon_atoms and b in carbon_atoms:
            adjacency[a].append(b)
            adjacency[b].append(a)

    def bfs_farthest(start: int, allowed: set[int]) -> tuple[int, int]:
        seen = {start}
        q = deque([(start, 0)])
        farthest = (start, 0)
        while q:
            node, dist = q.popleft()
            if dist > farthest[1]:
                farthest = (node, dist)
            for nxt in adjacency[node]:
                if nxt in allowed and nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, dist + 1))
        return farthest

    best = 1
    remaining = set(carbon_atoms)
    while remaining:
        start = next(iter(remaining))
        component = set()
        q = deque([start])
        remaining.remove(start)
        while q:
            node = q.popleft()
            component.add(node)
            for nxt in adjacency[node]:
                if nxt in remaining:
                    remaining.remove(nxt)
                    q.append(nxt)
        if len(component) <= best:
            continue
        end, _ = bfs_farthest(start, component)
        _, diameter_edges = bfs_farthest(end, component)
        best = max(best, diameter_edges + 1)
    return best


def prepare_train() -> tuple[list[str], list]:
    train = pd.read_csv(TRAIN_CSV)
    train["canonical_smiles"] = train["smiles"].map(canonicalize_smiles)
    train = train.dropna(subset=["canonical_smiles"]).drop_duplicates("canonical_smiles").copy()
    mols = train["canonical_smiles"].map(mol_from_smiles).tolist()
    fps = [morgan_fp(mol) for mol in mols]
    keep = [i for i, fp in enumerate(fps) if fp is not None]
    return [train["canonical_smiles"].iloc[i] for i in keep], [fps[i] for i in keep]


def nn_similarity_to_train(cansmi: object, fp, train_smiles: list[str], train_fps: list) -> float:
    if fp is None:
        return float("nan")
    sims = DataStructs.BulkTanimotoSimilarity(fp, train_fps)
    text = str(cansmi)
    # For training rows, remove self-hit(s); for generated rows there normally is no exact self-hit.
    for i, train_smi in enumerate(train_smiles):
        if train_smi == text:
            sims[i] = -1.0
    return float(max(sims)) if sims else float("nan")


def read_scope_frames() -> list[pd.DataFrame]:
    topk = pd.read_csv(TOPK_DIR / "top_molecules.csv")
    topk = topk[topk["dataset"].isin(["training", "rl_11", "rl_12"])].copy()
    topk["scope"] = topk["cutoff"].map(lambda k: f"Top{int(k)}")

    toppct = pd.read_csv(TOPPCT_DIR / "top_molecules.csv")
    toppct = toppct[toppct["dataset"].isin(["training", "rl_11", "rl_12"])].copy()
    toppct["scope"] = "Top10pct"

    cols = [
        "scope",
        "dataset",
        "rank",
        "canonical_smiles",
        "scaffold",
        "scaffold_novel",
        "token_len",
        "heavy_atoms",
        "eval_homo",
        "eval_gap",
        "eval_MolMR",
        "eval_LogP",
        "common_score",
        "reward",
    ]
    for frame in [topk, toppct]:
        for col in cols:
            if col not in frame.columns:
                frame[col] = np.nan
    return [topk[cols], toppct[cols]]


def add_metrics(frame: pd.DataFrame, train_smiles: list[str], train_fps: list) -> pd.DataFrame:
    frame = frame.copy()
    mols = frame["canonical_smiles"].map(mol_from_smiles).tolist()
    fps = [morgan_fp(mol) for mol in mols]
    frame["nn_tanimoto_to_train"] = [
        nn_similarity_to_train(cansmi, fp, train_smiles, train_fps)
        for cansmi, fp in zip(frame["canonical_smiles"], fps)
    ]
    frame["acyclic_carbon_chain_len"] = [longest_acyclic_carbon_chain_len(mol) for mol in mols]
    frame["long_chain_ge6"] = frame["acyclic_carbon_chain_len"].ge(6)
    frame["long_chain_ge8"] = frame["acyclic_carbon_chain_len"].ge(8)
    return frame


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scope, dataset), sub in frame.groupby(["scope", "dataset"], sort=False):
        non_empty = sub[sub["scaffold"].fillna("").ne("")]
        rows.append(
            {
                "scope": scope,
                "dataset": dataset,
                "n": int(len(sub)),
                "avg_common_score": float(sub["common_score"].mean()),
                "avg_reward": float(sub["reward"].mean()),
                "avg_homo": float(sub["eval_homo"].mean()),
                "avg_gap": float(sub["eval_gap"].mean()),
                "avg_MolMR": float(sub["eval_MolMR"].mean()),
                "avg_LogP": float(sub["eval_LogP"].mean()),
                "avg_nn_tanimoto_to_train": float(sub["nn_tanimoto_to_train"].mean()),
                "median_nn_tanimoto_to_train": float(sub["nn_tanimoto_to_train"].median()),
                "frac_nn_ge_0p4": float(sub["nn_tanimoto_to_train"].ge(0.4).mean()),
                "frac_nn_ge_0p5": float(sub["nn_tanimoto_to_train"].ge(0.5).mean()),
                "avg_token_len": float(sub["token_len"].mean()),
                "median_token_len": float(sub["token_len"].median()),
                "avg_heavy_atoms": float(sub["heavy_atoms"].mean()),
                "median_heavy_atoms": float(sub["heavy_atoms"].median()),
                "avg_acyclic_carbon_chain_len": float(sub["acyclic_carbon_chain_len"].mean()),
                "long_chain_ge6_frac": float(sub["long_chain_ge6"].mean()),
                "long_chain_ge8_frac": float(sub["long_chain_ge8"].mean()),
                "scaffold_novelty_nonempty": float(non_empty["scaffold_novel"].mean()) if len(non_empty) else np.nan,
                "empty_scaffold_frac": float(sub["scaffold"].fillna("").eq("").mean()),
                "effective_novel_fraction_all": float(
                    (sub["scaffold"].fillna("").ne("") & sub["scaffold_novel"].fillna(False)).mean()
                ),
                "unique_scaffolds": int(non_empty["scaffold"].nunique()),
            }
        )
    out = pd.DataFrame(rows)
    scope_order = {"Top1000": 0, "Top500": 1, "Top10pct": 2}
    dataset_order = {"rl_11": 0, "rl_12": 1, "training": 2}
    out["scope_order"] = out["scope"].map(scope_order)
    out["dataset_order"] = out["dataset"].map(dataset_order)
    out = out.sort_values(["scope_order", "dataset_order"]).drop(columns=["scope_order", "dataset_order"])
    return out


def main() -> None:
    train_smiles, train_fps = prepare_train()
    frames = [add_metrics(frame, train_smiles, train_fps) for frame in read_scope_frames()]
    detail = pd.concat(frames, ignore_index=True)
    summary = summarize(detail)
    detail.to_csv(OUT_DETAIL, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)
    print(f"Wrote {OUT_DETAIL}")
    print(f"Wrote {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
