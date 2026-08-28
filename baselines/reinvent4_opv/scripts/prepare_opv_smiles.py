#!/usr/bin/env python
"""Prepare canonical OPV SMILES files for REINVENT4."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger


REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = REPO_ROOT / "core" / "data"
RUN_ROOT = REPO_ROOT / "baselines" / "reinvent4_opv"


def canonicalize(smiles: str) -> str | None:
    if not isinstance(smiles, str):
        return None
    smiles = smiles.strip()
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def write_smiles(path: Path, smiles: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for smi in smiles:
            handle.write(f"{smi}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(DATA_ROOT / "opv.csv"),
    )
    parser.add_argument("--smiles-col", default="smiles")
    parser.add_argument(
        "--train-out",
        default=str(RUN_ROOT / "data" / "opv_train.smi"),
    )
    parser.add_argument(
        "--valid-out",
        default=str(RUN_ROOT / "data" / "opv_valid.smi"),
    )
    parser.add_argument(
        "--all-out",
        default=str(RUN_ROOT / "data" / "opv_all.smi"),
    )
    parser.add_argument("--valid-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    RDLogger.DisableLog("rdApp.*")
    df = pd.read_csv(args.input)
    if args.smiles_col not in df.columns:
        raise SystemExit(f"Missing SMILES column: {args.smiles_col}")

    valid: list[str] = []
    seen: set[str] = set()
    invalid = 0
    for raw in df[args.smiles_col]:
        can = canonicalize(raw)
        if can is None:
            invalid += 1
            continue
        if can in seen:
            continue
        seen.add(can)
        valid.append(can)

    rng = random.Random(args.seed)
    rng.shuffle(valid)
    n_valid = max(1, int(round(len(valid) * args.valid_frac)))
    valid_smiles = valid[:n_valid]
    train_smiles = valid[n_valid:]

    write_smiles(Path(args.train_out), train_smiles)
    write_smiles(Path(args.valid_out), valid_smiles)
    write_smiles(Path(args.all_out), valid)

    print(f"input_rows={len(df)}")
    print(f"canonical_unique={len(valid)}")
    print(f"invalid_or_empty={invalid}")
    print(f"train={len(train_smiles)} -> {args.train_out}")
    print(f"valid={len(valid_smiles)} -> {args.valid_out}")
    print(f"all={len(valid)} -> {args.all_out}")


if __name__ == "__main__":
    main()

