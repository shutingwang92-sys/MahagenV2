#!/usr/bin/env python3
"""Plot property distributions for Top1000 and Top10% molecules."""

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
except Exception:  # pragma: no cover - optional dependency
    gaussian_kde = None


DATASETS = ["training", "branch_OPV", "rl_10", "rl_11", "rl_12"]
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


def axis_edges(values: Iterable[np.ndarray]) -> np.ndarray:
    merged = np.concatenate([v for v in values if len(v) > 0])
    lo = float(np.percentile(merged, 0.5))
    hi = float(np.percentile(merged, 99.5))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        lo, hi = float(np.nanmin(merged)), float(np.nanmax(merged))
    span = hi - lo
    if span <= 0:
        span = max(abs(hi), 1.0) * 0.1
    margin = span * 0.1
    return np.linspace(lo - margin, hi + margin, BINS)


def kde_curve(vals: np.ndarray, grid: np.ndarray) -> np.ndarray | None:
    if gaussian_kde is None or len(vals) < 3 or np.nanstd(vals) <= 0:
        return None
    try:
        return gaussian_kde(vals)(grid)
    except Exception:
        return None


def plot_one(
    vals: np.ndarray,
    dataset: str,
    scope_label: str,
    xlabel: str,
    base_title: str,
    outpath: Path,
    edges: np.ndarray,
) -> None:
    color = COLORS.get(dataset, "#555555")
    fig, ax = plt.subplots(figsize=FIGSIZE)

    ax.hist(vals, bins=edges, density=True, alpha=0.45, color=color, edgecolor="none", label=dataset)
    grid = np.linspace(edges[0], edges[-1], 512)
    kde = kde_curve(vals, grid)
    if kde is not None:
        ax.plot(grid, kde, color=color, linewidth=2.0, alpha=0.95, label=f"{dataset} KDE")

    median = float(np.median(vals))
    mean = float(np.mean(vals))
    ax.axvline(median, color=color, linestyle="--", linewidth=2.0, label="Median")
    ax.axvline(mean, color="#333333", linestyle=":", linewidth=1.8, label="Mean")

    ax.set_xlim(float(edges[0]), float(edges[-1]))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.set_title(f"{base_title} - {dataset} {scope_label}")
    ax.grid(True, axis="y", alpha=0.15)
    ax.legend(frameon=False)

    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)


def build_value_cache(df: pd.DataFrame) -> Dict[Tuple[str, str, str], np.ndarray]:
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

    needed = ["scope", "dataset"] + [p[0] for p in PROPS]
    df = pd.read_excel(args.excel, sheet_name="top_molecules", usecols=needed)
    df = df[df["dataset"].isin(DATASETS) & df["scope"].isin(SCOPES.keys())].copy()

    cache = build_value_cache(df)
    outdir = Path(args.outdir)

    saved = []
    for scope, scope_dir in SCOPES.items():
        for col, fname, xlabel, title in PROPS:
            edges = axis_edges(cache[(scope, dataset, col)] for dataset in DATASETS)
            for dataset in DATASETS:
                vals = cache[(scope, dataset, col)]
                if len(vals) == 0:
                    raise ValueError(f"No values for {dataset} {scope} {col}")
                outpath = outdir / dataset / scope_dir / fname
                plot_one(vals, dataset, scope_dir, xlabel, title, outpath, edges)
                saved.append(outpath)

    print(f"[Done] saved {len(saved)} figures under {outdir}")
    for path in saved:
        print(path)


if __name__ == "__main__":
    main()
