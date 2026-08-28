#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = Path(os.environ.get("DATA_ROOT", str(REPO_ROOT / "core" / "data"))) / "opv.csv"
TARGETS = ("homo", "gap", "MolMR", "LogP")


def load_sa_scorer(graphdit_src: Path):
    import sys

    graphdit_pkg = graphdit_src / "graph_dit"
    sys.path.insert(0, str(graphdit_pkg))
    try:
        from metrics.property_metric import calculateScore

        return calculateScore
    except Exception as exc:
        print(f"Warning: GraphDiT SA scorer unavailable, using fallback SA=5.0: {exc}")
        return None
    finally:
        try:
            sys.path.remove(str(graphdit_pkg))
        except ValueError:
            pass


def canonicalize(smi: Any) -> tuple[str | None, Chem.Mol | None]:
    if pd.isna(smi):
        return None, None
    text = str(smi).strip()
    if not text:
        return None, None
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return None, None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True), mol


def prepare_frame(
    input_csv: Path,
    graphdit_src: Path,
    max_heavy_atoms: int,
    zscore_targets: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = pd.read_csv(input_csv)
    required = ["smiles", *TARGETS]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise SystemExit(f"Input CSV missing columns: {missing}")

    sa_score = load_sa_scorer(graphdit_src)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    invalid = 0
    duplicates = 0
    too_large = 0

    for _, row in df.iterrows():
        can, mol = canonicalize(row["smiles"])
        if can is None or mol is None:
            invalid += 1
            continue
        if can in seen:
            duplicates += 1
            continue
        heavy_atoms = mol.GetNumHeavyAtoms()
        if max_heavy_atoms > 0 and heavy_atoms > max_heavy_atoms:
            too_large += 1
            continue
        values = {target: pd.to_numeric(row[target], errors="coerce") for target in TARGETS}
        if any(pd.isna(value) for value in values.values()):
            invalid += 1
            continue

        seen.add(can)
        try:
            sa = float(sa_score(mol)) if sa_score is not None else 5.0
        except Exception:
            sa = 5.0
        sc = float(Descriptors.BertzCT(mol) / 100.0)

        rec: dict[str, Any] = {
            "smiles": can,
            "SA": sa,
            "SC": sc,
            "heavy_atoms": int(heavy_atoms),
        }
        for target in TARGETS:
            rec[target] = float(values[target])
        rows.append(rec)

    out = pd.DataFrame(rows)
    if out.empty:
        raise SystemExit("No valid OPV molecules remained after filtering")

    stats: dict[str, Any] = {
        "input_csv": str(input_csv),
        "raw_rows": int(len(df)),
        "valid_unique_rows": int(len(out)),
        "invalid_or_missing_rows": int(invalid),
        "duplicate_canonical_rows": int(duplicates),
        "max_heavy_atoms_filter": int(max_heavy_atoms),
        "too_large_rows": int(too_large),
        "targets": list(TARGETS),
    }

    for target in TARGETS:
        mean = float(out[target].mean())
        std = float(out[target].std(ddof=1))
        stats[f"{target}_mean"] = mean
        stats[f"{target}_std"] = std
        if zscore_targets:
            out[f"{target}_z"] = (out[target] - mean) / std

    if zscore_targets:
        stats["guidance_target"] = "-".join(f"{target}_z" for target in TARGETS)
    else:
        stats["guidance_target"] = "-".join(TARGETS)

    return out, stats


def write_csv_gz(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8", newline="") as fh:
        df.to_csv(fh, index=False)


def remove_if_exists(path: Path) -> None:
    if path.exists():
        path.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare OPV CSV for GraphDiT.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--out-root", required=True, help="GraphDiT OPV data root containing raw/ and processed/")
    parser.add_argument("--graphdit-src", required=True)
    parser.add_argument("--task-name", default="OPV")
    parser.add_argument("--max-heavy-atoms", type=int, default=0)
    parser.add_argument("--raw-targets", action="store_true", help="Use raw targets instead of z-scored conditions")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    RDLogger.DisableLog("rdApp.*")

    out_root = Path(args.out_root)
    task_name = args.task_name
    frame, stats = prepare_frame(
        input_csv=Path(args.input),
        graphdit_src=Path(args.graphdit_src),
        max_heavy_atoms=args.max_heavy_atoms,
        zscore_targets=not args.raw_targets,
    )

    raw_path = out_root / "raw" / f"{task_name}.csv.gz"
    meta_path = out_root / "raw" / f"{task_name}.meta.json"
    processed_path = out_root / "processed" / f"{task_name}.pt"
    stats_path = out_root / "raw" / f"{task_name}.prep.json"

    write_csv_gz(frame, raw_path)
    stats_path.write_text(json.dumps(stats, indent=2, sort_keys=True), encoding="utf-8")

    remove_if_exists(meta_path)
    remove_if_exists(processed_path)

    print(f"Wrote GraphDiT raw data: {raw_path}")
    print(f"Wrote prep stats: {stats_path}")
    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
