#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger


ROOT = Path(__file__).resolve().parents[2]
GRAPHDIT_METRICS = ROOT / "external/Graph-DiT/graph_dit"


def load_sa_scorer():
    sys.path.insert(0, str(GRAPHDIT_METRICS))
    from metrics.property_metric import calculateScore  # type: ignore

    return calculateScore


def canonicalize_smiles(text: object) -> str | None:
    smi = str(text).strip()
    if not smi or smi.lower() == "nan":
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    RDLogger.DisableLog("rdApp.*")
    calculate_sa = load_sa_scorer()

    df = pd.read_csv(args.input)
    if "smiles" not in df.columns:
        raise KeyError("Input CSV must contain a smiles column.")

    df["canonical_smiles"] = df["smiles"].map(canonicalize_smiles)
    before = len(df)
    df = df.dropna(subset=["canonical_smiles"]).drop_duplicates("canonical_smiles").copy()
    df["smiles"] = df["canonical_smiles"]
    df.drop(columns=["canonical_smiles"], inplace=True)

    mols = [Chem.MolFromSmiles(smi) for smi in df["smiles"].astype(str)]
    df["SA"] = [float(calculate_sa(mol)) if mol is not None else np.nan for mol in mols]

    if "reward" not in df.columns:
        if "common_score_rl12_formula" in df.columns:
            df["reward"] = pd.to_numeric(df["common_score_rl12_formula"], errors="coerce")
        elif "common_score_pred_formula" in df.columns:
            df["reward"] = pd.to_numeric(df["common_score_pred_formula"], errors="coerce")
        else:
            df["reward"] = np.nan

    if "rdkit_MolMR" not in df.columns and "pred_MolMR" in df.columns:
        df["rdkit_MolMR"] = np.nan
    if "rdkit_LogP" not in df.columns and "pred_LogP" in df.columns:
        df["rdkit_LogP"] = np.nan

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {out}")
    print(f"Rows: {before} -> valid unique {len(df)}")
    print(
        "SA summary:",
        {
            "mean": float(df["SA"].mean()),
            "median": float(df["SA"].median()),
            "lt5": int((df["SA"] < 5).sum()),
        },
    )


if __name__ == "__main__":
    main()
