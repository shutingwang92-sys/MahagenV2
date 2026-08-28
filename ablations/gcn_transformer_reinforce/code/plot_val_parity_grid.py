#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path
from typing import Iterable, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "ckpts" / "chemprop_DPER0_cv5_new_6_seed42"
DEFAULT_FONT_PATH = PROJECT_ROOT / "code" / "arial.ttf"
DEFAULT_TARGETS = ["homo", "gap", "MolMR", "LogP"]
TARGET_UNITS = {
    "homo": "eV",
    "gap": "eV",
    "MolMR": "cm$^3$/mol",
    "LogP": "",
}


def parse_folds(spec: str) -> List[int]:
    folds: List[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            folds.extend(range(lo, hi + 1))
        else:
            folds.append(int(part))
    return sorted(set(folds))


def setup_style(font_path: Path) -> None:
    try:
        if font_path.exists():
            fm.fontManager.addfont(str(font_path))
            prop = fm.FontProperties(fname=str(font_path))
            custom_font_name = prop.get_name()
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [custom_font_name, "Arial", "DejaVu Sans"]
            print(f"[font] loaded: {custom_font_name}")
        else:
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
            print(f"[font] not found: {font_path}; using default sans-serif")
    except Exception as e:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
        print(f"[font] load failed: {e}; using default sans-serif")

    plt.rcParams["mathtext.fontset"] = "stixsans"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 7
    plt.rcParams["axes.labelsize"] = 8
    plt.rcParams["axes.titlesize"] = 8
    plt.rcParams["xtick.labelsize"] = 7
    plt.rcParams["ytick.labelsize"] = 7
    plt.rcParams["legend.fontsize"] = 7


def get_chemprop_feature_args(data_root: Path, checkpoint_path: Path) -> List[str]:
    args_jsons = [
        data_root / "args.json",
        checkpoint_path.parent / "args.json",
        checkpoint_path.parent.parent / "args.json",
        checkpoint_path.parent.parent.parent / "args.json",
    ]
    train_cfg = {}
    for args_json in args_jsons:
        if args_json.exists():
            try:
                with open(args_json, "r", encoding="utf-8") as f:
                    train_cfg = json.load(f)
                break
            except Exception:
                train_cfg = {}

    feats = train_cfg.get("features_generator") or train_cfg.get("features_generators") or []
    if isinstance(feats, str):
        feats = [feats]
    feature_args: List[str] = []
    for feat in feats:
        feature_args += ["--features_generator", str(feat)]
    if "rdkit_2d_normalized" in feats:
        feature_args += ["--no_features_scaling"]
    elif bool(train_cfg.get("no_features_scaling", False)):
        feature_args += ["--no_features_scaling"]
    return feature_args


def write_smiles_only_csv(full_csv: Path, smiles_col: str = "smiles") -> Path:
    df = pd.read_csv(full_csv)
    if smiles_col not in df.columns:
        raise ValueError(f"{full_csv} does not contain smiles column '{smiles_col}'")
    tmp = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="", encoding="utf-8")
    with tmp:
        writer = csv.writer(tmp)
        writer.writerow(["smiles"])
        for smi in df[smiles_col].astype(str):
            writer.writerow([smi])
    return Path(tmp.name)


def generate_preds_with_chemprop(
    full_csv: Path,
    pred_csv: Path,
    checkpoint_path: Path,
    data_root: Path,
    targets: List[str],
    batch_size: int,
) -> None:
    try:
        import torch
        from chemprop.args import PredictArgs
        from chemprop.train import load_model, make_predictions
    except Exception as e:
        raise RuntimeError(
            "Prediction CSV is missing and chemprop could not be imported. "
            "Run with an existing *_preds.csv or activate the chemprop environment."
        ) from e

    original_torch_load = torch.load

    def _patched_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    smiles_csv = write_smiles_only_csv(full_csv)
    try:
        torch.load = _patched_load
        pred_csv.parent.mkdir(parents=True, exist_ok=True)
        args_list = [
            "--checkpoint_path",
            str(checkpoint_path),
            "--test_path",
            str(smiles_csv),
            "--preds_path",
            str(pred_csv),
            "--num_workers",
            "0",
            "--batch_size",
            str(batch_size),
        ]
        args_list += get_chemprop_feature_args(data_root, checkpoint_path)
        pred_args = PredictArgs().parse_args(args_list)
        if hasattr(pred_args, "smiles_columns"):
            pred_args.smiles_columns = ["smiles"]
        else:
            pred_args.smiles_column = "smiles"
        model_objects = load_model(pred_args, generator=False)
        preds = make_predictions(args=pred_args, model_objects=model_objects)
        pred_df = pd.DataFrame(np.asarray(preds, dtype=float), columns=targets)
        pred_df.to_csv(pred_csv, index=False)
        print(f"[pred] generated: {pred_csv}")
    finally:
        torch.load = original_torch_load
        try:
            smiles_csv.unlink()
        except Exception:
            pass


def normalize_pred_columns(pred_df: pd.DataFrame, targets: List[str]) -> pd.DataFrame:
    pred = pred_df.copy()
    lower_to_col = {c.lower(): c for c in pred.columns}
    rename = {}
    for t in targets:
        if f"{t}_pred" in pred.columns:
            continue
        if t in pred.columns:
            rename[t] = f"{t}_pred"
        elif t.lower() in lower_to_col:
            rename[lower_to_col[t.lower()]] = f"{t}_pred"
    pred = pred.rename(columns=rename)

    if all(f"{t}_pred" in pred.columns for t in targets):
        return pred

    numeric_cols = [c for c in pred.columns if c.lower() not in ("smiles", "smiles_0")]
    if len(numeric_cols) >= len(targets):
        pred = pred.rename(columns={c: f"{t}_pred" for c, t in zip(numeric_cols, targets)})
    return pred


def load_fold_data(
    data_root: Path,
    fold: int,
    split: str,
    targets: List[str],
    make_preds: bool,
    batch_size: int,
) -> pd.DataFrame | None:
    folder = data_root / f"fold_{fold}"
    true_csv = folder / f"{split}_full.csv"
    pred_csv = folder / f"{split}_preds.csv"
    checkpoint_path = folder / "model_0" / "model.pt"

    if not true_csv.exists():
        print(f"[skip] missing true CSV: {true_csv}")
        return None
    if not pred_csv.exists():
        if make_preds:
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Missing checkpoint for prediction: {checkpoint_path}")
            generate_preds_with_chemprop(true_csv, pred_csv, checkpoint_path, data_root, targets, batch_size)
        else:
            raise FileNotFoundError(
                f"Missing prediction CSV: {pred_csv}. "
                f"Use --make-preds to generate it from {checkpoint_path}."
            )

    y = pd.read_csv(true_csv)
    p = normalize_pred_columns(pd.read_csv(pred_csv), targets)
    missing = [t for t in targets if t not in y.columns or f"{t}_pred" not in p.columns]
    if missing:
        raise ValueError(f"Missing target/pred columns for fold {fold}: {missing}")

    cols_true = ["smiles"] + targets if "smiles" in y.columns else targets
    cols_pred = [f"{t}_pred" for t in targets]
    df = pd.concat(
        [y[cols_true].reset_index(drop=True), p[cols_pred].reset_index(drop=True)],
        axis=1,
    )
    df["fold"] = fold
    df["split"] = split
    print(f"[load] fold={fold} split={split} rows={len(df)}")
    return df


def get_stats(y_true: np.ndarray, y_pred: np.ndarray):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return r2, mae, rmse


def get_limits(y_true: np.ndarray, y_pred: np.ndarray):
    vmin, vmax = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    span = max(vmax - vmin, 1e-8)
    return vmin - span * 0.05, vmax + span * 0.05


def plot_individual_targets(val_df: pd.DataFrame, target_list: List[str], out_dir: Path):
    for t in target_list:
        y_true = pd.to_numeric(val_df[t], errors="coerce")
        y_pred = pd.to_numeric(val_df[f"{t}_pred"], errors="coerce")
        mask = y_true.notna() & y_pred.notna()
        y_true = y_true[mask].astype(float).values
        y_pred = y_pred[mask].astype(float).values
        if len(y_true) == 0:
            print(f"[skip] no valid values for {t}")
            continue

        lo, hi = get_limits(y_true, y_pred)
        r2, mae, rmse = get_stats(y_true, y_pred)
        unit = TARGET_UNITS.get(t, "")
        unit_str = f" {unit}" if unit else ""
        label_suffix = f" ({unit})" if unit else ""

        g = sns.JointGrid(x=y_true, y=y_pred, height=3.5, ratio=5)
        g.plot_joint(
            plt.scatter,
            color="#4c72b0",
            s=15,
            alpha=0.7,
            edgecolor="white",
            linewidth=0.4,
        )
        g.plot_marginals(sns.kdeplot, fill=True, color="#4c72b0", alpha=0.3, linewidth=0)
        g.ax_joint.plot([lo, hi], [lo, hi], "--", color="gray", linewidth=1.0, alpha=0.8)
        g.ax_joint.set_xlabel(f"True {t}{label_suffix}")
        g.ax_joint.set_ylabel(f"Predicted {t}{label_suffix}")
        g.ax_joint.set_xlim(lo, hi)
        g.ax_joint.set_ylim(lo, hi)

        stats_text = f"MAE: {mae:.4f}{unit_str}\nRMSE: {rmse:.4f}{unit_str}\nR$^2$: {r2:.4f}"
        props = dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="black", linewidth=0.5)
        g.ax_joint.text(0.95, 0.05, stats_text, transform=g.ax_joint.transAxes, ha="right", va="bottom", bbox=props)

        fname = out_dir / f"parity_{t}.png"
        g.savefig(fname, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"[plot] saved: {fname}")


def plot_summary_grid(val_df: pd.DataFrame, target_list: List[str], out_dir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(7, 7))
    axes = axes.ravel()

    for i, t in enumerate(target_list):
        ax = axes[i]
        if t not in val_df.columns or f"{t}_pred" not in val_df.columns:
            ax.axis("off")
            continue

        y_true = pd.to_numeric(val_df[t], errors="coerce")
        y_pred = pd.to_numeric(val_df[f"{t}_pred"], errors="coerce")
        mask = y_true.notna() & y_pred.notna()
        y_true = y_true[mask].astype(float).values
        y_pred = y_pred[mask].astype(float).values
        if len(y_true) == 0:
            ax.axis("off")
            continue

        lo, hi = get_limits(y_true, y_pred)
        r2, mae, rmse = get_stats(y_true, y_pred)
        unit = TARGET_UNITS.get(t, "")
        unit_str = f" {unit}" if unit else ""
        label_suffix = f" ({unit})" if unit else ""

        ax.scatter(y_true, y_pred, color="#4c72b0", s=15, alpha=0.7, edgecolor="white", linewidth=0.4)
        ax.plot([lo, hi], [lo, hi], "--", color="gray", linewidth=1.0, alpha=0.8)
        ax.set_title(t, fontweight="bold")
        ax.set_xlabel(f"True {t}{label_suffix}")
        ax.set_ylabel(f"Predicted {t}{label_suffix}")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")

        stats_text = f"MAE: {mae:.4f}{unit_str}\nRMSE: {rmse:.4f}{unit_str}\nR$^2$: {r2:.4f}"
        props = dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="black", linewidth=0.5)
        ax.text(0.95, 0.05, stats_text, transform=ax.transAxes, ha="right", va="bottom", bbox=props, fontsize=6)

    plt.tight_layout()
    fname = out_dir / "parity_summary_grid.png"
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[plot] saved summary: {fname}")


def main():
    ap = argparse.ArgumentParser(description="Plot Chemprop true-vs-predicted parity grids.")
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT), help="Chemprop checkpoint directory containing fold_*/")
    ap.add_argument("--out-dir", default="", help="Output directory; default: <data-root>/parity_plots_<split>")
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--folds", default="0", help="Fold list/range, e.g. '0', '0,1,2', or '0-4'")
    ap.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS)
    ap.add_argument("--font-path", default=str(DEFAULT_FONT_PATH))
    ap.add_argument("--make-preds", action="store_true", help="Generate missing <split>_preds.csv from model_0/model.pt")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else data_root / f"parity_plots_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_style(Path(args.font_path))

    dfs = []
    for fold in parse_folds(args.folds):
        df = load_fold_data(
            data_root=data_root,
            fold=fold,
            split=args.split,
            targets=list(args.targets),
            make_preds=bool(args.make_preds),
            batch_size=int(args.batch_size),
        )
        if df is not None:
            dfs.append(df)

    if not dfs:
        raise FileNotFoundError("No fold data was loaded. Check --data-root, --split, and --folds.")

    val = pd.concat(dfs, ignore_index=True)
    merged_csv = out_dir / f"{args.split}_parity_merged.csv"
    val.to_csv(merged_csv, index=False)
    print(f"[data] merged rows={len(val)} -> {merged_csv}")

    plot_individual_targets(val, list(args.targets), out_dir)
    plot_summary_grid(val, list(args.targets), out_dir)
    print("[done] parity plots generated.")


if __name__ == "__main__":
    main()
