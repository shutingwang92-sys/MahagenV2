#!/usr/bin/env python3
"""Overlay Top1000/Top10% property distributions against training references."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scipy.stats import gaussian_kde
except Exception:  # pragma: no cover
    gaussian_kde = None


DATASETS = ["training", "branch_OPV", "rl_10", "rl_11", "rl_12"]
TARGET_DATASETS = ["training", "branch_OPV", "rl_10", "rl_11", "rl_12"]
SCOPES = {"Top1000": "top1000", "Top10pct": "top10%"}
PROPS = [
    ("eval_homo", "figure_c_homo.png", "HOMO (eV)", "(c) Distribution of HOMO"),
    ("eval_gap", "figure_d_gap.png", "Gap (eV)", "(d) Distribution of Gap"),
    ("eval_MolMR", "figure_e_molmr.png", "MolMR (a.u.)", "(e) Distribution of MolMR"),
    ("eval_LogP", "figure_f_logp.png", "LogP", "(f) Distribution of LogP"),
]
COLORS = {
    "training": "#1f77b4",
    "branch_OPV": "#2ca02c",
    "rl_10": "#ffb000",
    "rl_11": "#d62728",
    "rl_12": "#9467bd",
}

FIGSIZE = (7.2, 5.2)
DPI = 300
BINS = 50
GRID_ALPHA = 0.15

mpl.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "legend.fontsize": 11,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "axes.linewidth": 1.2,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
    }
)


def numeric_values(series: pd.Series) -> np.ndarray:
    vals = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return vals.to_numpy(dtype=float)


def axis_edges(arrays: Iterable[np.ndarray]) -> np.ndarray:
    vals = np.concatenate([a for a in arrays if len(a) > 0])
    lo = float(np.percentile(vals, 0.5))
    hi = float(np.percentile(vals, 99.5))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
    span = hi - lo
    if span <= 0:
        span = max(abs(hi), 1.0) * 0.1
    margin = span * 0.1
    return np.linspace(lo - margin, hi + margin, BINS)


def kde_curve(vals: np.ndarray, grid: np.ndarray) -> np.ndarray | None:
    if len(vals) < 3 or np.nanstd(vals) <= 0:
        return None
    if gaussian_kde is not None:
        try:
            return gaussian_kde(vals)(grid)
        except Exception:
            pass

    # Lightweight fallback when scipy is unavailable: density histogram plus
    # Gaussian-like smoothing, then interpolate onto the plot grid.
    hist_bins = max(30, min(120, int(np.sqrt(len(vals))) * 2))
    counts, edges = np.histogram(vals, bins=hist_bins, range=(grid[0], grid[-1]), density=True)
    centers = (edges[:-1] + edges[1:]) / 2.0
    sigma = 2.0
    radius = 8
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()
    smooth = np.convolve(counts, kernel, mode="same")
    return np.interp(grid, centers, smooth, left=0.0, right=0.0)


def label_for(dataset: str, scope_dir: str) -> str:
    if dataset == "training":
        return f"Training {scope_dir}"
    if dataset == "branch_OPV":
        return f"branch_OPV {scope_dir}"
    return f"{dataset} {scope_dir}"


def plot_pair(
    train_vals: np.ndarray,
    target_vals: np.ndarray,
    target: str,
    scope_dir: str,
    xlabel: str,
    title: str,
    outpath: Path,
    edges: np.ndarray,
) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    train_color = COLORS["training"]
    target_color = COLORS[target]

    ax.hist(
        train_vals,
        bins=edges,
        density=True,
        alpha=0.42,
        color=train_color,
        edgecolor="none",
        label=label_for("training", scope_dir),
    )
    if target != "training":
        ax.hist(
            target_vals,
            bins=edges,
            density=True,
            alpha=0.42,
            color=target_color,
            edgecolor="none",
            label=label_for(target, scope_dir),
        )

    grid = np.linspace(edges[0], edges[-1], 512)
    kde_train = kde_curve(train_vals, grid)
    if kde_train is not None:
        ax.plot(grid, kde_train, color=train_color, linewidth=2.0, label="Training KDE")

    if target != "training":
        kde_target = kde_curve(target_vals, grid)
        if kde_target is not None:
            ax.plot(grid, kde_target, color=target_color, linewidth=2.0, label=f"{target} KDE")

    ax.axvline(np.median(train_vals), color=train_color, linestyle="--", linewidth=2.0, label="Training median")
    if target != "training":
        ax.axvline(
            np.median(target_vals),
            color=target_color,
            linestyle="-.",
            linewidth=2.0,
            label=f"{target} median",
        )

    ax.set_xlim(float(edges[0]), float(edges[-1]))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.set_title(f"{title} - {target} vs training")
    ax.grid(True, axis="y", alpha=GRID_ALPHA)
    ax.legend(frameon=False)
    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath)
    plt.close(fig)


def plot_all(
    values: Dict[str, np.ndarray],
    scope_dir: str,
    xlabel: str,
    title: str,
    outpath: Path,
    edges: np.ndarray,
) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    grid = np.linspace(edges[0], edges[-1], 512)

    for dataset in DATASETS:
        vals = values[dataset]
        color = COLORS[dataset]
        kde = kde_curve(vals, grid)
        if kde is not None:
            ax.plot(grid, kde, color=color, linewidth=2.2, label=label_for(dataset, scope_dir))
        ax.axvline(np.median(vals), color=color, linestyle="--", linewidth=1.3, alpha=0.8)

    ax.set_xlim(float(edges[0]), float(edges[-1]))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.set_title(f"{title} - five-way comparison {scope_dir}")
    ax.grid(True, axis="y", alpha=GRID_ALPHA)
    ax.legend(frameon=False)
    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath)
    plt.close(fig)


def build_cache(df: pd.DataFrame) -> Dict[Tuple[str, str, str], np.ndarray]:
    cache: Dict[Tuple[str, str, str], np.ndarray] = {}
    for scope in SCOPES:
        for dataset in DATASETS:
            sub = df[(df["scope"] == scope) & (df["dataset"] == dataset)]
            for col, _, _, _ in PROPS:
                cache[(scope, dataset, col)] = numeric_values(sub[col])
    return cache


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--excel", required=True, help="06-12.xlsx path")
    parser.add_argument("--outdir", required=True, help="Output top directory")
    args = parser.parse_args()

    columns = ["scope", "dataset"] + [p[0] for p in PROPS]
    df = pd.read_excel(args.excel, sheet_name="top_molecules", usecols=columns)
    df = df[df["dataset"].isin(DATASETS) & df["scope"].isin(SCOPES.keys())].copy()
    cache = build_cache(df)
    outdir = Path(args.outdir)

    saved = []
    for scope, scope_dir in SCOPES.items():
        for col, filename, xlabel, title in PROPS:
            all_edges = axis_edges(cache[(scope, dataset, col)] for dataset in DATASETS)
            train_vals = cache[(scope, "training", col)]
            for target in TARGET_DATASETS:
                target_vals = cache[(scope, target, col)]
                if len(train_vals) == 0 or len(target_vals) == 0:
                    raise ValueError(f"Missing values for {scope} {target} {col}")
                outpath = outdir / target / scope_dir / filename
                plot_pair(train_vals, target_vals, target, scope_dir, xlabel, title, outpath, all_edges)
                saved.append(outpath)

            all_values = {dataset: cache[(scope, dataset, col)] for dataset in DATASETS}
            outpath = outdir / "comparison_all" / scope_dir / filename
            plot_all(all_values, scope_dir, xlabel, title, outpath, all_edges)
            saved.append(outpath)

    print(f"[Done] saved {len(saved)} overlay figures under {outdir}")
    for path in saved:
        print(path)


if __name__ == "__main__":
    main()
