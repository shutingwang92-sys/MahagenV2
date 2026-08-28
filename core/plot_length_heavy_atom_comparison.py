#!/usr/bin/env python3
"""Compare mean SELFIES length and RDKit heavy-atom count for molecule sets."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger


RDLogger.DisableLog("rdApp.*")


RL12 = "GAT+Transformer+PPO"
BRANCH = "GCN+RNN+Reinforce"
TRAIN = "Training set"
COLORS = {
    TRAIN: "#2ca25f",
    RL12: "#c51b7d",
    BRANCH: "#d95f02",
}
FILL_COLORS = {
    TRAIN: "#a8ddb5",
    RL12: "#f1b6da",
    BRANCH: "#fdb863",
}

SELFIES_TOKEN_RE = re.compile(r"\[[^\]]+\]")


mpl.rcParams.update(
    {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
    }
)


def selfies_length(value: object) -> float:
    if pd.isna(value):
        return np.nan
    return float(len(SELFIES_TOKEN_RE.findall(str(value))))


def heavy_atom_count(smiles: object) -> float:
    if pd.isna(smiles):
        return np.nan
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return np.nan
    return float(mol.GetNumHeavyAtoms())


def read_molecules(path: Path, label: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    df.rename(columns={c: c.replace("\ufeff", "").strip() for c in df.columns}, inplace=True)
    if "selfies" not in df.columns or "smiles" not in df.columns:
        raise KeyError(f"{path} must contain selfies and smiles columns")
    out = pd.DataFrame(
        {
            "model": label,
            "selfies_length": df["selfies"].map(selfies_length),
            "heavy_atoms": df["smiles"].map(heavy_atom_count),
        }
    )
    return out.dropna()


def summary(values: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in values.groupby("model", sort=False):
        for metric in ["selfies_length", "heavy_atoms"]:
            vals = group[metric].to_numpy(dtype=float)
            rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "n": len(vals),
                    "mean": np.mean(vals),
                    "std": np.std(vals, ddof=1),
                    "sem": np.std(vals, ddof=1) / np.sqrt(len(vals)),
                    "ci95_low": np.mean(vals) - 1.96 * np.std(vals, ddof=1) / np.sqrt(len(vals)),
                    "ci95_high": np.mean(vals) + 1.96 * np.std(vals, ddof=1) / np.sqrt(len(vals)),
                    "median": np.median(vals),
                    "q25": np.percentile(vals, 25),
                    "q75": np.percentile(vals, 75),
                    "min": np.min(vals),
                    "max": np.max(vals),
                }
            )
    return pd.DataFrame(rows)


def plot(summary_df: pd.DataFrame, out_png: Path, out_pdf: Path) -> None:
    metric_info = [
        ("selfies_length", "SELFIES token length", "Mean SELFIES tokens"),
        ("heavy_atoms", "Heavy-atom count (RDKit)", "Mean heavy atoms"),
    ]
    order = [TRAIN, RL12, BRANCH]
    short_labels = ["Training\nset", "GAT+Transformer\n+PPO", "GCN+RNN\n+Reinforce"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.35), constrained_layout=True)

    for panel, (ax, (metric, title, xlabel)) in zip(["A", "B"], zip(axes, metric_info)):
        sub = summary_df[summary_df["metric"] == metric].set_index("model").loc[order]
        x = np.arange(len(sub))
        means = sub["mean"].to_numpy()
        ci_low = sub["ci95_low"].to_numpy()
        ci_high = sub["ci95_high"].to_numpy()
        yerr = np.vstack([means - ci_low, ci_high - means])
        labels = list(sub.index)
        colors = [COLORS[label] for label in labels]
        fill_colors = [FILL_COLORS[label] for label in labels]

        bars = ax.bar(
            x,
            means,
            yerr=yerr,
            capsize=4,
            width=0.58,
            color=fill_colors,
            edgecolor=colors,
            linewidth=1.2,
            alpha=0.82,
            error_kw={"elinewidth": 0.9, "capthick": 0.9, "ecolor": "#333333"},
            zorder=3,
        )

        ymax = max(means.max(), ci_high.max()) * 1.18
        ax.set_ylim(0, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels)
        ax.set_ylabel(xlabel)
        ax.set_title(f"{panel}  {title}", loc="left", fontweight="bold", pad=4)
        ax.grid(True, axis="y", color="#e5e5e5", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar, mean in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                mean + ymax * 0.035,
                f"{mean:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#222222",
            )

    fig.suptitle("Molecular size comparison (mean ± 95% CI)", fontsize=10.4, fontweight="bold")
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--rl12", type=Path, required=True)
    parser.add_argument("--branch-opv", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()

    values = pd.concat(
        [
            read_molecules(args.train, TRAIN),
            read_molecules(args.rl12, RL12),
            read_molecules(args.branch_opv, BRANCH),
        ],
        ignore_index=True,
    )
    args.outdir.mkdir(parents=True, exist_ok=True)
    values_path = args.outdir / "length_heavy_atom_values.csv"
    summary_path = args.outdir / "length_heavy_atom_summary.csv"
    png_path = args.outdir / "length_heavy_atom_comparison.png"
    pdf_path = args.outdir / "length_heavy_atom_comparison.pdf"

    summary_df = summary(values)
    values.to_csv(values_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    plot(summary_df, png_path, pdf_path)

    print(f"[saved] {png_path}")
    print(f"[saved] {pdf_path}")
    print(f"[saved] {summary_path}")
    print(f"[saved] {values_path}")


if __name__ == "__main__":
    main()
