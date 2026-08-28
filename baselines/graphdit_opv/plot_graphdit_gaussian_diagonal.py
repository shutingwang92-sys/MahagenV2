#!/usr/bin/env python3
from __future__ import annotations

import math
import os
import re
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tr-molgen-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = Path(os.environ.get("GRAPHDIT_RUN_ROOT", str(REPO_ROOT / "baselines" / "graphdit_opv")))
OVERLAP_DIR = BASE_DIR / "graphdit"
RAW_ONLY_DIR = BASE_DIR / "graphdit_raw_only"
RAW_TOP100_CSV = RAW_ONLY_DIR / "selected_raw_top100.csv"
OVERLAP_CSV = RAW_ONLY_DIR / "clean_raw_top100_overlap.csv"

HARTREE_TO_EV = 27.211386245988
FLOAT_RE = re.compile(r"[+-]?\d+\.\d+(?:[DEde][+-]?\d+)?")


def parse_float_values(text: str) -> list[float]:
    return [float(token.replace("D", "E").replace("d", "E")) for token in FLOAT_RE.findall(text)]


def parse_frontier_orbitals(log_path: Path) -> dict[str, float]:
    lines = log_path.read_text(errors="replace").splitlines()

    alpha_homo = None
    alpha_lumo = None
    beta_homo = None
    beta_lumo = None
    previous_orbital = None

    for line in lines:
        if "Alpha  occ. eigenvalues" in line:
            vals = parse_float_values(line.split("--", 1)[-1])
            if vals:
                alpha_homo = vals[-1]
            previous_orbital = "alpha_occ"
        elif "Alpha virt. eigenvalues" in line:
            vals = parse_float_values(line.split("--", 1)[-1])
            if vals and previous_orbital == "alpha_occ":
                alpha_lumo = vals[0]
            previous_orbital = "alpha_virt"
        elif "Beta  occ. eigenvalues" in line:
            vals = parse_float_values(line.split("--", 1)[-1])
            if vals:
                beta_homo = vals[-1]
            previous_orbital = "beta_occ"
        elif "Beta virt. eigenvalues" in line:
            vals = parse_float_values(line.split("--", 1)[-1])
            if vals and previous_orbital == "beta_occ":
                beta_lumo = vals[0]
            previous_orbital = "beta_virt"

    occupied = [v for v in (alpha_homo, beta_homo) if v is not None]
    virtual = [v for v in (alpha_lumo, beta_lumo) if v is not None]
    if not occupied or not virtual:
        raise ValueError("No complete frontier orbital block was found")

    homo = max(occupied) * HARTREE_TO_EV
    lumo = min(virtual) * HARTREE_TO_EV
    return {
        "dft_homo": homo,
        "dft_lumo": lumo,
        "dft_gap": lumo - homo,
        "alpha_homo_hartree": alpha_homo,
        "alpha_lumo_hartree": alpha_lumo,
        "beta_homo_hartree": beta_homo,
        "beta_lumo_hartree": beta_lumo,
    }


def metrics(pred: pd.Series, dft: pd.Series) -> dict[str, float]:
    pred_arr = pred.to_numpy(dtype=float)
    dft_arr = dft.to_numpy(dtype=float)
    diff = pred_arr - dft_arr
    ss_res = float(np.sum((dft_arr - pred_arr) ** 2))
    ss_tot = float(np.sum((dft_arr - np.mean(dft_arr)) ** 2))
    return {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(math.sqrt(np.mean(diff**2))),
        "bias_pred_minus_dft": float(np.mean(diff)),
        "pearson_r": float(np.corrcoef(pred_arr, dft_arr)[0, 1]) if len(pred_arr) > 1 else float("nan"),
        "r2_y_equals_x": float(1 - ss_res / ss_tot) if ss_tot else float("nan"),
    }


def set_diag_axes(ax, x_values, y_values) -> None:
    vals = np.concatenate([np.asarray(x_values, dtype=float), np.asarray(y_values, dtype=float)])
    lo = float(np.nanmin(vals))
    hi = float(np.nanmax(vals))
    span = hi - lo
    pad = max(span * 0.08, 0.15)
    lo -= pad
    hi += pad
    ax.plot([lo, hi], [lo, hi], color="#222222", linewidth=1.1, linestyle="--", label="y = x")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="#dddddd", linewidth=0.8, alpha=0.85)
    ax.tick_params(direction="in", length=3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def load_raw_top100_manifest() -> pd.DataFrame:
    raw = pd.read_csv(RAW_TOP100_CSV, low_memory=False)
    raw.columns = raw.columns.str.strip()
    raw["raw_rank"] = pd.to_numeric(raw["raw_rank"], errors="coerce").astype("Int64")
    raw["pred_homo"] = pd.to_numeric(raw["pred_homo"], errors="coerce")
    raw["pred_gap"] = pd.to_numeric(raw["pred_gap"], errors="coerce")

    overlap = pd.read_csv(OVERLAP_CSV, low_memory=False)
    overlap.columns = overlap.columns.str.strip()
    overlap["clean_rank"] = pd.to_numeric(overlap["clean_rank"], errors="coerce").astype("Int64")
    overlap["raw_rank"] = pd.to_numeric(overlap["raw_rank"], errors="coerce").astype("Int64")
    raw_to_clean = {
        int(row.raw_rank): int(row.clean_rank)
        for row in overlap.itertuples(index=False)
        if not pd.isna(row.raw_rank) and not pd.isna(row.clean_rank)
    }

    records = []
    for row in raw.sort_values("raw_rank").itertuples(index=False):
        raw_rank = int(row.raw_rank)
        clean_rank = raw_to_clean.get(raw_rank)
        if clean_rank is None:
            source = "raw_only"
            task_id = raw_rank
            task_dir = RAW_ONLY_DIR / "tasks" / f"task_{task_id:03d}"
        else:
            source = "overlap_clean"
            task_id = clean_rank
            task_dir = OVERLAP_DIR / "tasks" / f"task_{task_id:03d}"

        records.append(
            {
                "raw_rank": raw_rank,
                "clean_rank": clean_rank,
                "source": source,
                "task_id": task_id,
                "task_dir": str(task_dir),
                "smiles": getattr(row, "smiles"),
                "pred_homo": float(row.pred_homo),
                "pred_gap": float(row.pred_gap),
                "reward": float(row.reward) if hasattr(row, "reward") and not pd.isna(row.reward) else float("nan"),
            }
        )

    manifest = pd.DataFrame(records)
    if len(manifest) != 100:
        raise RuntimeError(f"Expected 100 raw top molecules, found {len(manifest)}")
    return manifest


def parse_completed_points(manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    point_rows = []
    status_rows = []

    for row in manifest.itertuples(index=False):
        log_path = Path(row.task_dir) / "gaussian.log"
        status = {
            "raw_rank": row.raw_rank,
            "clean_rank": row.clean_rank,
            "source": row.source,
            "task_id": row.task_id,
            "task_dir": row.task_dir,
            "log_path": str(log_path),
            "log_exists": log_path.exists(),
            "normal_termination_count": 0,
            "included": False,
            "status": "missing_log",
        }
        if not log_path.exists():
            status_rows.append(status)
            continue

        text = log_path.read_text(errors="replace")
        normal_count = text.count("Normal termination of Gaussian")
        status["normal_termination_count"] = normal_count
        if normal_count < 2:
            status["status"] = "incomplete_gaussian"
            status_rows.append(status)
            continue

        try:
            parsed = parse_frontier_orbitals(log_path)
        except ValueError as exc:
            status["status"] = f"parse_failed: {exc}"
            status_rows.append(status)
            continue

        status["included"] = True
        status["status"] = "included"
        status_rows.append(status)

        point = {
            "raw_rank": row.raw_rank,
            "clean_rank": row.clean_rank,
            "source": row.source,
            "task_id": row.task_id,
            "task_dir": row.task_dir,
            "smiles": row.smiles,
            "reward": row.reward,
            "pred_homo": row.pred_homo,
            "pred_gap": row.pred_gap,
            "normal_termination_count": normal_count,
        }
        point.update(parsed)
        point_rows.append(point)

    points = pd.DataFrame(point_rows).sort_values("raw_rank").reset_index(drop=True)
    status = pd.DataFrame(status_rows).sort_values("raw_rank").reset_index(drop=True)
    return points, status


def make_metrics(points: pd.DataFrame) -> pd.DataFrame:
    metric_rows = []
    for prop, pred_col, dft_col in [
        ("homo", "pred_homo", "dft_homo"),
        ("gap", "pred_gap", "dft_gap"),
    ]:
        row = {"dataset": "graphdit", "property": prop, "n": len(points)}
        row.update(metrics(points[pred_col], points[dft_col]))
        metric_rows.append(row)
    return pd.DataFrame(metric_rows)


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.dpi": 180,
            "savefig.dpi": 300,
        }
    )


def plot_single_diagonal(
    points: pd.DataFrame,
    metrics_df: pd.DataFrame,
    pred_col: str,
    dft_col: str,
    title: str,
    prop: str,
    out_png: Path,
    out_pdf: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(4.9, 4.7), constrained_layout=True)
    ax.scatter(
        points[pred_col],
        points[dft_col],
        s=36,
        color="#2f6f9f",
        edgecolor="white",
        linewidth=0.65,
        alpha=0.93,
        label=f"graphdit (n={len(points)})",
        zorder=3,
    )
    set_diag_axes(ax, points[pred_col], points[dft_col])
    m = metrics_df[(metrics_df["dataset"] == "graphdit") & (metrics_df["property"] == prop)].iloc[0]
    ax.set_title(
        f"{title} (n={len(points)}, MAE={m.mae:.2f} eV, RMSE={m.rmse:.2f} eV, r={m.pearson_r:.2f})"
    )
    ax.set_xlabel(f"Predicted {title} (eV)")
    ax.set_ylabel(f"Gaussian DFT {title} (eV)")
    ax.legend(frameon=False, loc="best", fontsize=8)
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    manifest = load_raw_top100_manifest()
    points, status = parse_completed_points(manifest)
    if points.empty:
        raise RuntimeError("No completed Gaussian points were parsed.")

    points["homo_error_pred_minus_dft"] = points["pred_homo"] - points["dft_homo"]
    points["gap_error_pred_minus_dft"] = points["pred_gap"] - points["dft_gap"]

    metrics_df = make_metrics(points)

    points_csv = BASE_DIR / "graphdit_gaussian_dft_completed.csv"
    status_csv = BASE_DIR / "graphdit_gaussian_status.csv"
    metrics_csv = BASE_DIR / "graphdit_gaussian_dft_metrics.csv"
    homo_png = BASE_DIR / "graphdit_gaussian_homo_diagonal_completed.png"
    homo_pdf = BASE_DIR / "graphdit_gaussian_homo_diagonal_completed.pdf"
    gap_png = BASE_DIR / "graphdit_gaussian_gap_diagonal_completed.png"
    gap_pdf = BASE_DIR / "graphdit_gaussian_gap_diagonal_completed.pdf"
    legacy_plot_png = BASE_DIR / "graphdit_gaussian_dft_diagonal_completed.png"
    legacy_plot_pdf = BASE_DIR / "graphdit_gaussian_dft_diagonal_completed.pdf"

    points.to_csv(points_csv, index=False)
    status.to_csv(status_csv, index=False)
    metrics_df.to_csv(metrics_csv, index=False)
    set_plot_style()
    plot_single_diagonal(points, metrics_df, "pred_homo", "dft_homo", "HOMO", "homo", homo_png, homo_pdf)
    plot_single_diagonal(points, metrics_df, "pred_gap", "dft_gap", "HOMO-LUMO Gap", "gap", gap_png, gap_pdf)
    legacy_plot_png.unlink(missing_ok=True)
    legacy_plot_pdf.unlink(missing_ok=True)

    print(f"manifest_n={len(manifest)}")
    print(f"included_n={len(points)}")
    print(status["status"].value_counts().to_string())
    print(metrics_df.to_string(index=False))
    print(f"points_csv={points_csv}")
    print(f"status_csv={status_csv}")
    print(f"metrics_csv={metrics_csv}")
    print(f"homo_png={homo_png}")
    print(f"homo_pdf={homo_pdf}")
    print(f"gap_png={gap_png}")
    print(f"gap_pdf={gap_pdf}")


if __name__ == "__main__":
    main()
