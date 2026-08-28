#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors


REPO_ROOT = Path(__file__).resolve().parents[3]
SHARED_PREDICTOR_ROOT = Path(
    os.environ.get("SHARED_PREDICTOR_ROOT", str(REPO_ROOT / "assets" / "shared_predictor"))
)
FULL_ASSET_ROOT = Path(
    os.environ.get("FULL_ASSET_ROOT", str(REPO_ROOT / "assets" / "full_model"))
)
DEFAULT_CHECKPOINT_DIR = (
    SHARED_PREDICTOR_ROOT / "chemprop_DPER0_cv5_new_6_seed42" / "fold_0" / "model_0"
)
DEFAULT_STATS_JSON = FULL_ASSET_ROOT / "ckpts" / "OPV_predictor_stats_seed42.json"

TARGETS = ("homo", "gap", "MolMR", "LogP")
PRED_COLS = {
    "homo": "pred_homo",
    "gap": "pred_gap",
    "MolMR": "pred_MolMR",
    "LogP": "pred_LogP",
}
WEIGHTS = {"homo": -0.35, "gap": -0.35, "MolMR": 0.20, "LogP": 0.10}


def signed_weights(raw_weights: list[float] | None) -> dict[str, float]:
    if raw_weights is None:
        return dict(WEIGHTS)
    if len(raw_weights) != 4:
        raise ValueError("--weights requires four values: homo gap MolMR LogP")
    return {
        "homo": -float(raw_weights[0]),
        "gap": -float(raw_weights[1]),
        "MolMR": float(raw_weights[2]),
        "LogP": float(raw_weights[3]),
    }


def patch_torch_load() -> None:
    import torch

    original_load = torch.load

    def patched_load(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = patched_load


def pick_smiles_column(df: pd.DataFrame) -> str:
    candidates = [
        "SMILES",
        "smiles",
        "Smiles",
        "smile",
        "canonical_smiles",
        "RDKit_SMILES (REINVENT)",
    ]
    for col in candidates:
        if col in df.columns:
            return col
    for col in df.columns:
        if "smiles" in col.lower():
            return col
    return str(df.columns[0])


def canonicalize_samples(df: pd.DataFrame, smiles_col: str) -> tuple[pd.DataFrame, dict[str, int]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    invalid = 0
    duplicates = 0

    for _, row in df.iterrows():
        raw = row.get(smiles_col)
        smi = "" if pd.isna(raw) else str(raw).strip()
        if not smi:
            invalid += 1
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            invalid += 1
            continue
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        if canonical in seen:
            duplicates += 1
            continue
        seen.add(canonical)

        rec = row.to_dict()
        rec["original_smiles"] = smi
        rec["smiles"] = canonical
        rec["heavy_atoms"] = int(mol.GetNumHeavyAtoms())
        rec["rdkit_LogP"] = float(Crippen.MolLogP(mol))
        rec["rdkit_MolMR"] = float(Crippen.MolMR(mol))
        rec["mol_wt"] = float(Descriptors.MolWt(mol))
        records.append(rec)

    stats = {
        "raw_rows": int(len(df)),
        "valid_unique_rows": int(len(records)),
        "invalid_rows": int(invalid),
        "duplicate_canonical_rows": int(duplicates),
    }
    return pd.DataFrame(records), stats


def find_train_args(checkpoint: Path) -> Path | None:
    base = checkpoint if checkpoint.is_dir() else checkpoint.parent
    search_dirs = [base]
    search_dirs.extend(list(base.parents)[:6])
    for directory in search_dirs:
        for name in ("args.json", "train_args.json"):
            candidate = directory / name
            if candidate.exists():
                return candidate
    return None


def chemprop_feature_args(checkpoint: Path) -> list[str]:
    feats: list[str] = []
    no_features_scaling = False
    args_json = find_train_args(checkpoint)

    if args_json is not None:
        with args_json.open("r", encoding="utf-8") as fh:
            cfg = json.load(fh)
        raw_feats = cfg.get("features_generator") or cfg.get("features_generators")
        if isinstance(raw_feats, str):
            feats = [raw_feats]
        elif isinstance(raw_feats, list):
            feats = [str(item) for item in raw_feats]

        if "features_scaling" in cfg:
            no_features_scaling = not bool(cfg["features_scaling"])
        if "no_features_scaling" in cfg:
            no_features_scaling = bool(cfg["no_features_scaling"])

    if not feats:
        feats = ["rdkit_2d_normalized"]
        no_features_scaling = True

    args: list[str] = []
    for feat in feats:
        args.extend(["--features_generator", feat])
    if no_features_scaling or "rdkit_2d_normalized" in feats:
        args.append("--no_features_scaling")
    return args


def load_chemprop(checkpoint: Path, batch_size: int, workdir: Path):
    patch_torch_load()
    import chemprop
    from chemprop.args import PredictArgs
    from chemprop.train import load_model, make_predictions

    dummy_test = workdir / "chemprop_dummy_test.csv"
    dummy_preds = workdir / "chemprop_dummy_preds.csv"
    dummy_test.write_text("smiles\nC\n", encoding="utf-8")

    args_list: list[str] = []
    if checkpoint.is_file():
        args_list.extend(["--checkpoint_path", str(checkpoint)])
    else:
        args_list.extend(["--checkpoint_dir", str(checkpoint)])
    args_list.extend(chemprop_feature_args(checkpoint))
    args_list.extend(
        [
            "--test_path",
            str(dummy_test),
            "--preds_path",
            str(dummy_preds),
            "--num_workers",
            "0",
            "--batch_size",
            str(batch_size),
        ]
    )

    pred_args = PredictArgs().parse_args(args_list)
    if hasattr(pred_args, "smiles_columns"):
        pred_args.smiles_columns = ["smiles"]
    elif hasattr(pred_args, "smiles_column"):
        pred_args.smiles_column = "smiles"

    model_objects = load_model(args=pred_args, generator=False)
    target_columns: list[str] = []
    try:
        tail = model_objects[-1]
        if isinstance(tail, (list, tuple)):
            target_columns = [str(item) for item in tail]
    except Exception:
        target_columns = []

    print(f"Chemprop version: {chemprop.__version__}")
    print(f"Chemprop target columns: {target_columns or list(TARGETS)}")
    return pred_args, model_objects, make_predictions, target_columns


def coerce_predictions(preds: Any) -> np.ndarray:
    rows: list[list[float]] = []
    for row in preds:
        if row is None:
            rows.append([np.nan] * len(TARGETS))
            continue
        vals = list(row)
        if len(vals) < len(TARGETS):
            vals = vals + [np.nan] * (len(TARGETS) - len(vals))
        rows.append([float(vals[i]) if vals[i] is not None else np.nan for i in range(len(TARGETS))])
    return np.asarray(rows, dtype=float)


def predict_properties(
    smiles: list[str],
    checkpoint: Path,
    batch_size: int,
    chunk_size: int,
) -> tuple[np.ndarray, list[str]]:
    with tempfile.TemporaryDirectory(prefix="reinvent4_opv_predict_") as tmp:
        pred_args, model_objects, make_predictions, target_columns = load_chemprop(
            checkpoint, batch_size, Path(tmp)
        )
        chunks: list[np.ndarray] = []
        for start in range(0, len(smiles), chunk_size):
            stop = min(start + chunk_size, len(smiles))
            smi2d = [[smi] for smi in smiles[start:stop]]
            preds = make_predictions(args=pred_args, smiles=smi2d, model_objects=model_objects)
            chunks.append(coerce_predictions(preds))
            print(f"Predicted {stop}/{len(smiles)} molecules")
    return np.vstack(chunks), target_columns


def add_predictions(df: pd.DataFrame, preds: np.ndarray, target_columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    lower_to_idx = {name.lower(): idx for idx, name in enumerate(target_columns)}
    for default_idx, target in enumerate(TARGETS):
        idx = lower_to_idx.get(target.lower(), default_idx)
        out[PRED_COLS[target]] = preds[:, idx]
    return out


def add_common_score(df: pd.DataFrame, stats_json: Path, weights: dict[str, float] | None = None) -> pd.DataFrame:
    out = df.copy()
    weights = weights or WEIGHTS
    with stats_json.open("r", encoding="utf-8") as fh:
        stats = json.load(fh)
    means = stats["means"]
    stds = stats["stds"]

    score = pd.Series(0.0, index=out.index, dtype=float)
    for target in TARGETS:
        z = (pd.to_numeric(out[PRED_COLS[target]], errors="coerce") - means[target]) / stds[target]
        contrib_col = f"{target}_contrib_rl12_formula"
        out[contrib_col] = weights[target] * z
        score += out[contrib_col]
    out["common_score_rl12_formula"] = score
    return out


def add_reinvent_score_if_present(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("Score", "score", "total_score", "reinvent_score"):
        if col in out.columns:
            out["reinvent_score"] = pd.to_numeric(out[col], errors="coerce")
            break
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict OPV properties for REINVENT4 samples with the existing Chemprop model."
    )
    parser.add_argument("--samples", required=True, help="REINVENT4 sampling CSV")
    parser.add_argument("--out", required=True, help="Output CSV with pred_homo/pred_gap/pred_MolMR/pred_LogP")
    parser.add_argument("--checkpoint-dir", default=str(DEFAULT_CHECKPOINT_DIR))
    parser.add_argument("--stats-json", default=str(DEFAULT_STATS_JSON))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=10000)
    parser.add_argument("--max-rows", type=int, default=0, help="Optional smoke-test limit before deduplication")
    parser.add_argument(
        "--weights",
        nargs=4,
        type=float,
        metavar=("HOMO", "GAP", "MOLMR", "LOGP"),
        help="Unsigned common-score weights in homo gap MolMR LogP order. HOMO/GAP are minimized.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    RDLogger.DisableLog("rdApp.*")

    sample_path = Path(args.samples)
    out_path = Path(args.out)
    checkpoint = Path(args.checkpoint_dir)
    stats_json = Path(args.stats_json)

    df = pd.read_csv(sample_path)
    if args.max_rows and args.max_rows > 0:
        df = df.head(args.max_rows).copy()
    smiles_col = pick_smiles_column(df)
    clean, clean_stats = canonicalize_samples(df, smiles_col)
    if clean.empty:
        raise SystemExit(f"No valid molecules found in {sample_path}")

    preds, target_columns = predict_properties(
        clean["smiles"].astype(str).tolist(),
        checkpoint=checkpoint,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
    )
    clean = add_predictions(clean, preds, target_columns)
    clean = add_reinvent_score_if_present(clean)
    clean = add_common_score(clean, stats_json, signed_weights(args.weights))
    clean = clean.dropna(subset=[PRED_COLS[target] for target in TARGETS]).copy()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out_path, index=False)

    print(f"Read sample CSV: {sample_path}")
    print(f"SMILES column: {smiles_col}")
    print(json.dumps(clean_stats, indent=2, sort_keys=True))
    print(f"Wrote predicted property CSV: {out_path}")


if __name__ == "__main__":
    main()
