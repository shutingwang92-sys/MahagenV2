#!/usr/bin/env python3
"""Create a Figure 2 draft comparing RL12 and branch_OPV generated OPV candidates."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


LABEL_RL12 = "GAT+Transformer+PPO"
LABEL_BRANCH = "GCN+RNN+Reinforce"

COLORS = {
    LABEL_RL12: "#1f77b4",
    LABEL_BRANCH: "#d95f02",
    "Training set": "#8a8a8a",
    "Target": "#2ca02c",
}


mpl.rcParams.update(
    {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.linewidth": 1.0,
        "font.family": "DejaVu Sans",
    }
)


def read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    df.rename(columns={c: c.replace("\ufeff", "").strip() for c in df.columns}, inplace=True)
    return df


def numeric(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        raise KeyError(f"Missing column {col!r}; columns={list(df.columns)}")
    out = pd.to_numeric(df[col], errors="coerce")
    return out.replace([np.inf, -np.inf], np.nan)


def finite_frame(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        out[col] = numeric(out, col)
    return out.dropna(subset=cols)


def sample_df(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(df) <= n:
        return df
    return df.sample(n=n, random_state=seed)


def rates(
    df: pd.DataFrame,
    train_q: dict[str, dict[str, float]],
    unique_ratio: float,
) -> dict[str, float]:
    h = numeric(df, "pred_homo")
    g = numeric(df, "pred_gap")
    m = numeric(df, "pred_MolMR")
    l = numeric(df, "pred_LogP")
    sa = numeric(df, "SA")

    low_gap = g <= train_q["gap"]["q25"]
    low_homo = h <= train_q["homo"]["q50"]
    synth = sa <= 3.0
    balanced = (
        h.between(train_q["homo"]["q25"], train_q["homo"]["q75"])
        & g.between(train_q["gap"]["q25"], train_q["gap"]["q75"])
        & m.between(train_q["MolMR"]["q25"], train_q["MolMR"]["q75"])
        & l.between(train_q["LogP"]["q25"], train_q["LogP"]["q75"])
    )

    return {
        "Unique ratio": unique_ratio,
        "SA <= 3": float(synth.mean()),
        "Gap <= train Q25": float(low_gap.mean()),
        "Low Gap + SA <= 3": float((low_gap & synth).mean()),
        "Low Gap + Low HOMO + SA <= 3": float((low_gap & low_homo & synth).mean()),
        "All 4 in train IQR": float(balanced.mean()),
    }


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        va="top",
        ha="left",
    )


def plot_target_rect(
    ax: plt.Axes,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    label: str | None = None,
) -> None:
    rect = Rectangle(
        (xmin, ymin),
        xmax - xmin,
        ymax - ymin,
        facecolor=COLORS["Target"],
        edgecolor=COLORS["Target"],
        alpha=0.11,
        linewidth=1.2,
        label=label,
        zorder=0,
    )
    ax.add_patch(rect)


def make_figure(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    train = finite_frame(read_csv(args.train), ["homo", "gap", "MolMR", "LogP"])
    rl12 = finite_frame(
        read_csv(args.rl12_dedup), ["pred_homo", "pred_gap", "pred_MolMR", "pred_LogP", "SA"]
    )
    branch = finite_frame(
        read_csv(args.branch_dedup), ["pred_homo", "pred_gap", "pred_MolMR", "pred_LogP", "SA"]
    )
    rl12_all = read_csv(args.rl12_all)
    branch_all = read_csv(args.branch_all)

    train_q = {
        prop: {
            "q25": float(train[prop].quantile(0.25)),
            "q50": float(train[prop].quantile(0.50)),
            "q75": float(train[prop].quantile(0.75)),
        }
        for prop in ["homo", "gap", "MolMR", "LogP"]
    }

    unique = {
        LABEL_RL12: len(rl12) / len(rl12_all),
        LABEL_BRANCH: len(branch) / len(branch_all),
    }
    metric_table = pd.DataFrame(
        [
            {"model": LABEL_RL12, **rates(rl12, train_q, unique[LABEL_RL12])},
            {"model": LABEL_BRANCH, **rates(branch, train_q, unique[LABEL_BRANCH])},
        ]
    )

    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    summary_path = outdir / "figure2_rl12_vs_branch_metrics.csv"
    metric_table.to_csv(summary_path, index=False)

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # Panel A: HOMO-Gap target region.
    train_a = sample_df(train, args.train_sample, 11)
    rl12_a = sample_df(rl12, args.model_sample, 12)
    branch_a = sample_df(branch, args.model_sample, 13)
    all_gap = np.concatenate([train["gap"].to_numpy(), rl12["pred_gap"].to_numpy(), branch["pred_gap"].to_numpy()])
    all_homo = np.concatenate([train["homo"].to_numpy(), rl12["pred_homo"].to_numpy(), branch["pred_homo"].to_numpy()])
    xlim_a = (float(np.percentile(all_gap, 0.5)), float(np.percentile(all_gap, 99.2)))
    ylim_a = (float(np.percentile(all_homo, 0.8)), float(np.percentile(all_homo, 99.2)))
    plot_target_rect(
        ax_a,
        xlim_a[0],
        train_q["gap"]["q25"],
        ylim_a[0],
        train_q["homo"]["q50"],
        "Low-gap/low-HOMO region",
    )
    ax_a.scatter(train_a["gap"], train_a["homo"], s=5, color=COLORS["Training set"], alpha=0.10, linewidths=0, label="Training set")
    ax_a.scatter(rl12_a["pred_gap"], rl12_a["pred_homo"], s=9, color=COLORS[LABEL_RL12], alpha=0.22, linewidths=0, label=LABEL_RL12)
    ax_a.scatter(branch_a["pred_gap"], branch_a["pred_homo"], s=9, color=COLORS[LABEL_BRANCH], alpha=0.22, linewidths=0, label=LABEL_BRANCH)
    ax_a.axvline(train_q["gap"]["q25"], color="black", linestyle="--", linewidth=1.0)
    ax_a.axhline(train_q["homo"]["q50"], color="black", linestyle="--", linewidth=1.0)
    ax_a.set_xlim(*xlim_a)
    ax_a.set_ylim(*ylim_a)
    ax_a.set_xlabel("Predicted gap (eV)")
    ax_a.set_ylabel("Predicted HOMO (eV)")
    ax_a.set_title("Target-region enrichment")
    ax_a.legend(frameon=False, loc="upper right", markerscale=1.5)
    add_panel_label(ax_a, "A")

    # Panel B: SA-Gap trade-off.
    all_sa = np.concatenate([rl12["SA"].to_numpy(), branch["SA"].to_numpy()])
    xlim_b = xlim_a
    ylim_b = (float(np.percentile(all_sa, 0.5)), float(np.percentile(all_sa, 99.0)))
    plot_target_rect(
        ax_b,
        xlim_b[0],
        train_q["gap"]["q25"],
        ylim_b[0],
        3.0,
        "Low-gap/synthesizable region",
    )
    ax_b.scatter(rl12_a["pred_gap"], rl12_a["SA"], s=9, color=COLORS[LABEL_RL12], alpha=0.24, linewidths=0, label=LABEL_RL12)
    ax_b.scatter(branch_a["pred_gap"], branch_a["SA"], s=9, color=COLORS[LABEL_BRANCH], alpha=0.24, linewidths=0, label=LABEL_BRANCH)
    ax_b.axvline(train_q["gap"]["q25"], color="black", linestyle="--", linewidth=1.0)
    ax_b.axhline(3.0, color="black", linestyle="--", linewidth=1.0)
    ax_b.set_xlim(*xlim_b)
    ax_b.set_ylim(*ylim_b)
    ax_b.set_xlabel("Predicted gap (eV)")
    ax_b.set_ylabel("SA score")
    ax_b.set_title("Low-gap and synthesizability trade-off")
    ax_b.legend(frameon=False, loc="upper right", markerscale=1.5)
    add_panel_label(ax_b, "B")

    # Panel C: hit rates.
    hit_metrics = [
        "SA <= 3",
        "Gap <= train Q25",
        "Low Gap + SA <= 3",
        "Low Gap + Low HOMO + SA <= 3",
    ]
    x = np.arange(len(hit_metrics))
    width = 0.37
    vals_rl = [metric_table.loc[0, m] * 100 for m in hit_metrics]
    vals_br = [metric_table.loc[1, m] * 100 for m in hit_metrics]
    ax_c.bar(x - width / 2, vals_rl, width, color=COLORS[LABEL_RL12], label=LABEL_RL12)
    ax_c.bar(x + width / 2, vals_br, width, color=COLORS[LABEL_BRANCH], label=LABEL_BRANCH)
    for i, value in enumerate(vals_rl):
        ax_c.text(i - width / 2, value + 1.2, f"{value:.1f}", ha="center", va="bottom", fontsize=8.5)
    for i, value in enumerate(vals_br):
        ax_c.text(i + width / 2, value + 1.2, f"{value:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(["SA <= 3", "Gap <= Q25", "Gap+SA", "Gap+HOMO+SA"], rotation=16, ha="right")
    ax_c.set_ylabel("Hit rate (%)")
    ax_c.set_ylim(0, max(vals_rl + vals_br) * 1.22)
    ax_c.set_title("Yield of desired candidates")
    ax_c.grid(True, axis="y", alpha=0.18)
    ax_c.legend(frameon=False, loc="upper right")
    add_panel_label(ax_c, "C")

    # Panel D: uniqueness and OPV-like balanced region.
    quality_metrics = ["Unique ratio", "All 4 in train IQR"]
    x2 = np.arange(len(quality_metrics))
    vals_rl2 = [metric_table.loc[0, m] * 100 for m in quality_metrics]
    vals_br2 = [metric_table.loc[1, m] * 100 for m in quality_metrics]
    ax_d.bar(x2 - width / 2, vals_rl2, width, color=COLORS[LABEL_RL12], label=LABEL_RL12)
    ax_d.bar(x2 + width / 2, vals_br2, width, color=COLORS[LABEL_BRANCH], label=LABEL_BRANCH)
    for i, value in enumerate(vals_rl2):
        ax_d.text(i - width / 2, value + 1.5, f"{value:.1f}", ha="center", va="bottom", fontsize=8.5)
    for i, value in enumerate(vals_br2):
        ax_d.text(i + width / 2, value + 1.5, f"{value:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax_d.set_xticks(x2)
    ax_d.set_xticklabels(["Unique molecules", "Balanced OPV-like region"])
    ax_d.set_ylabel("Rate (%)")
    ax_d.set_ylim(0, 108)
    ax_d.set_title("Diversity and distributional balance")
    ax_d.grid(True, axis="y", alpha=0.18)
    ax_d.legend(frameon=False, loc="upper right")
    add_panel_label(ax_d, "D")

    fig.suptitle("Figure 2. Comparison of generated OPV candidates", fontsize=15, fontweight="bold")
    png_path = outdir / "figure2_rl12_vs_branch_comparison.png"
    pdf_path = outdir / "figure2_rl12_vs_branch_comparison.pdf"
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--rl12-dedup", type=Path, required=True)
    parser.add_argument("--rl12-all", type=Path, required=True)
    parser.add_argument("--branch-dedup", type=Path, required=True)
    parser.add_argument("--branch-all", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--train-sample", type=int, default=18000)
    parser.add_argument("--model-sample", type=int, default=14000)
    args = parser.parse_args()

    png_path, pdf_path, summary_path = make_figure(args)
    print(f"[saved] {png_path}")
    print(f"[saved] {pdf_path}")
    print(f"[saved] {summary_path}")


if __name__ == "__main__":
    main()
