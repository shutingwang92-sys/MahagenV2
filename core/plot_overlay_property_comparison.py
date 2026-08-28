#!/usr/bin/env python3
"""Overlay OPV property distributions for two generated sets and training data."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROPERTIES = [
    {
        "key": "homo",
        "train_col": "homo",
        "gen_col": "pred_homo",
        "xlabel": "HOMO (eV)",
        "title": "(c) Distribution of HOMO",
        "outfile": "figure_c_homo.png",
    },
    {
        "key": "gap",
        "train_col": "gap",
        "gen_col": "pred_gap",
        "xlabel": "Gap (eV)",
        "title": "(d) Distribution of Gap",
        "outfile": "figure_d_gap.png",
    },
    {
        "key": "molmr",
        "train_col": "MolMR",
        "gen_col": "pred_MolMR",
        "xlabel": "MolMR (a.u.)",
        "title": "(e) Distribution of MolMR",
        "outfile": "figure_e_molmr.png",
    },
    {
        "key": "logp",
        "train_col": "LogP",
        "gen_col": "pred_LogP",
        "xlabel": "LogP",
        "title": "(f) Distribution of LogP",
        "outfile": "figure_f_logp.png",
    },
]


COLORS = {
    "Training set": "#2ca25f",
    "GAT+Transformer+PPO": "#c51b7d",
    "GCN+RNN+Reinforce": "#d95f02",
}


mpl.rcParams.update(
    {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "legend.fontsize": 10.5,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "axes.linewidth": 1.2,
    }
)


def read_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    df.rename(columns={c: c.replace("\ufeff", "").strip() for c in df.columns}, inplace=True)
    return df


def numeric_values(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        raise KeyError(f"Missing column {col!r}; available columns: {list(df.columns)}")
    values = pd.to_numeric(df[col], errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    return values.to_numpy(dtype=float)


def smooth_density(values: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    density, _ = np.histogram(values, bins=edges, density=True)
    centers = (edges[:-1] + edges[1:]) / 2.0

    sigma_bins = 1.25
    radius = int(np.ceil(4 * sigma_bins))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / sigma_bins) ** 2)
    kernel /= kernel.sum()
    smooth = np.convolve(density, kernel, mode="same")
    return centers, smooth


def common_edges(groups: list[np.ndarray], bins: int) -> np.ndarray:
    merged = np.concatenate([g for g in groups if g.size])
    lo = np.percentile(merged, 0.5)
    hi = np.percentile(merged, 99.5)
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        lo = float(np.nanmin(merged))
        hi = float(np.nanmax(merged))
    margin = max((hi - lo) * 0.08, 1e-6)
    return np.linspace(lo - margin, hi + margin, bins + 1)


def plot_property(
    outpath: Path,
    title: str,
    xlabel: str,
    groups: dict[str, np.ndarray],
    bins: int,
) -> None:
    edges = common_edges(list(groups.values()), bins)
    fig, ax = plt.subplots(figsize=(7.2, 5.2))

    for label, values in groups.items():
        color = COLORS[label]
        ax.hist(
            values,
            bins=edges,
            density=True,
            histtype="stepfilled",
            alpha=0.18,
            color=color,
            edgecolor="none",
            label="_nolegend_",
        )

    for label, values in groups.items():
        color = COLORS[label]
        centers, density = smooth_density(values, edges)
        ax.plot(centers, density, color=color, linewidth=2.3, label=label)
        ax.axvline(
            np.median(values),
            color=color,
            linestyle="--",
            linewidth=1.6,
            alpha=0.9,
        )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.grid(True, axis="y", alpha=0.16)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)


def write_summary(outpath: Path, data: dict[str, dict[str, np.ndarray]]) -> None:
    rows = []
    for prop, groups in data.items():
        for label, values in groups.items():
            rows.append(
                {
                    "property": prop,
                    "dataset": label,
                    "n": values.size,
                    "mean": np.mean(values),
                    "std": np.std(values, ddof=1),
                    "median": np.median(values),
                    "q25": np.percentile(values, 25),
                    "q75": np.percentile(values, 75),
                    "min": np.min(values),
                    "max": np.max(values),
                }
            )
    pd.DataFrame(rows).to_csv(outpath, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--rl12", type=Path, required=True)
    parser.add_argument("--branch-opv", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--bins", type=int, default=50)
    args = parser.parse_args()

    train_df = read_table(args.train)
    rl12_df = read_table(args.rl12)
    branch_df = read_table(args.branch_opv)

    args.outdir.mkdir(parents=True, exist_ok=True)

    summary_data: dict[str, dict[str, np.ndarray]] = {}
    for prop in PROPERTIES:
        groups = {
            "Training set": numeric_values(train_df, prop["train_col"]),
            "GAT+Transformer+PPO": numeric_values(rl12_df, prop["gen_col"]),
            "GCN+RNN+Reinforce": numeric_values(branch_df, prop["gen_col"]),
        }
        summary_data[prop["key"]] = groups
        plot_property(
            args.outdir / prop["outfile"],
            prop["title"],
            prop["xlabel"],
            groups,
            args.bins,
        )

    write_summary(args.outdir / "property_distribution_summary.csv", summary_data)


if __name__ == "__main__":
    main()
