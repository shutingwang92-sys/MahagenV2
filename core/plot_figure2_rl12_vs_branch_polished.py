#!/usr/bin/env python3
"""Polished Figure 2 draft for RL12 vs branch_OPV."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


RL12 = "GAT+Transformer+PPO"
BRANCH = "GCN+RNN+Reinforce"

BLUE = "#2563a7"
ORANGE = "#d55e00"
GRAY = "#9b9b9b"
GREEN = "#2e7d32"
LIGHT_GREEN = "#e9f4ea"
GRID = "#e6e6e6"
TEXT = "#202020"


mpl.rcParams.update(
    {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 8.7,
        "axes.titlesize": 9.8,
        "axes.labelsize": 9.0,
        "legend.fontsize": 7.7,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#2b2b2b",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
    }
)


def read_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    df.rename(columns={c: c.replace("\ufeff", "").strip() for c in df.columns}, inplace=True)
    return df


def numeric(df: pd.DataFrame, col: str) -> pd.Series:
    out = pd.to_numeric(df[col], errors="coerce")
    return out.replace([np.inf, -np.inf], np.nan)


def finite(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        out[col] = numeric(out, col)
    return out.dropna(subset=cols)


def quantile_limits(*arrays: np.ndarray, lo: float = 0.8, hi: float = 99.2) -> tuple[float, float]:
    vals = np.concatenate([np.asarray(a, dtype=float) for a in arrays])
    return float(np.percentile(vals, lo)), float(np.percentile(vals, hi))


def smooth2d(hist: np.ndarray) -> np.ndarray:
    kernel = np.array([1, 4, 6, 4, 1], dtype=float)
    kernel /= kernel.sum()
    out = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), 0, hist)
    out = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), 1, out)
    return out


def density_contours(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    color: str,
    levels: tuple[float, ...],
    bins: int = 88,
    linewidth: float = 1.2,
    alpha: float = 0.95,
) -> None:
    hist, xedges, yedges = np.histogram2d(x, y, bins=bins, range=[xlim, ylim], density=True)
    hist = smooth2d(hist)
    z = hist.T
    zmax = float(np.nanmax(z))
    if zmax <= 0:
        return
    xx = (xedges[:-1] + xedges[1:]) / 2
    yy = (yedges[:-1] + yedges[1:]) / 2
    contour_levels = [zmax * lv for lv in levels]
    ax.contour(xx, yy, z, levels=contour_levels, colors=color, linewidths=linewidth, alpha=alpha)


def training_background(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    bins: int = 90,
) -> None:
    hist, xedges, yedges = np.histogram2d(x, y, bins=bins, range=[xlim, ylim], density=True)
    z = smooth2d(hist).T
    vmax = np.percentile(z[z > 0], 99.0) if np.any(z > 0) else 1.0
    ax.imshow(
        z,
        extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
        origin="lower",
        aspect="auto",
        cmap="Greys",
        alpha=0.28,
        vmin=0,
        vmax=vmax,
        interpolation="bilinear",
    )


def add_target_box(
    ax: plt.Axes,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    x_threshold: float,
    y_threshold: float,
    y_low_is_good: bool,
    label: str,
) -> None:
    ymin, ymax = ylim
    box_y0 = ymin if y_low_is_good else y_threshold
    box_y1 = y_threshold if y_low_is_good else ymax
    rect = Rectangle(
        (xlim[0], box_y0),
        x_threshold - xlim[0],
        box_y1 - box_y0,
        facecolor=LIGHT_GREEN,
        edgecolor=GREEN,
        linewidth=0.9,
        alpha=0.92,
        zorder=0,
    )
    ax.add_patch(rect)
    ax.axvline(x_threshold, color="#2b2b2b", linestyle=(0, (4, 3)), linewidth=0.9)
    ax.axhline(y_threshold, color="#2b2b2b", linestyle=(0, (4, 3)), linewidth=0.9)
    ax.text(
        xlim[0] + 0.03 * (xlim[1] - xlim[0]),
        box_y1 - 0.06 * (ylim[1] - ylim[0]) if y_low_is_good else box_y0 + 0.06 * (ylim[1] - ylim[0]),
        label,
        color=GREEN,
        fontsize=7.7,
        va="top" if y_low_is_good else "bottom",
        ha="left",
    )


def style_axis(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.55, alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.04,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        color=TEXT,
        va="top",
        ha="left",
    )


def hit_rates(df: pd.DataFrame, q: dict[str, dict[str, float]], unique_ratio: float) -> dict[str, float]:
    h = numeric(df, "pred_homo")
    g = numeric(df, "pred_gap")
    m = numeric(df, "pred_MolMR")
    l = numeric(df, "pred_LogP")
    sa = numeric(df, "SA")
    low_gap = g <= q["gap"]["q25"]
    low_homo = h <= q["homo"]["q50"]
    synth = sa <= 3.0
    balanced = (
        h.between(q["homo"]["q25"], q["homo"]["q75"])
        & g.between(q["gap"]["q25"], q["gap"]["q75"])
        & m.between(q["MolMR"]["q25"], q["MolMR"]["q75"])
        & l.between(q["LogP"]["q25"], q["LogP"]["q75"])
    )
    return {
        "SA <= 3": float(synth.mean() * 100),
        "Gap <= train Q25": float(low_gap.mean() * 100),
        "Low Gap + SA <= 3": float((low_gap & synth).mean() * 100),
        "Low Gap + Low HOMO + SA <= 3": float((low_gap & low_homo & synth).mean() * 100),
        "Unique ratio": float(unique_ratio * 100),
        "Balanced OPV-like region": float(balanced.mean() * 100),
    }


def paired_horizontal_bars(
    ax: plt.Axes,
    labels: list[str],
    rl_values: list[float],
    br_values: list[float],
    xmax: float,
    title: str,
) -> None:
    y = np.arange(len(labels))
    height = 0.34
    ax.barh(y - height / 2, rl_values, height=height, color=BLUE, label=RL12)
    ax.barh(y + height / 2, br_values, height=height, color=ORANGE, label=BRANCH)
    for i, (rv, bv) in enumerate(zip(rl_values, br_values)):
        ax.text(rv + xmax * 0.012, i - height / 2, f"{rv:.1f}", va="center", ha="left", fontsize=7.5, color=TEXT)
        ax.text(bv + xmax * 0.012, i + height / 2, f"{bv:.1f}", va="center", ha="left", fontsize=7.5, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Rate (%)")
    ax.set_title(title, loc="left", pad=5)
    style_axis(ax)
    ax.grid(True, axis="x", color=GRID, linewidth=0.55, alpha=0.8)
    ax.grid(False, axis="y")


def make(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    train = finite(read_table(args.train), ["homo", "gap", "MolMR", "LogP"])
    rl12 = finite(read_table(args.rl12_dedup), ["pred_homo", "pred_gap", "pred_MolMR", "pred_LogP", "SA"])
    branch = finite(read_table(args.branch_dedup), ["pred_homo", "pred_gap", "pred_MolMR", "pred_LogP", "SA"])
    rl12_all = read_table(args.rl12_all)
    branch_all = read_table(args.branch_all)

    q = {
        prop: {
            "q25": float(train[prop].quantile(0.25)),
            "q50": float(train[prop].quantile(0.50)),
            "q75": float(train[prop].quantile(0.75)),
        }
        for prop in ["homo", "gap", "MolMR", "LogP"]
    }
    rl_rates = hit_rates(rl12, q, len(rl12) / len(rl12_all))
    br_rates = hit_rates(branch, q, len(branch) / len(branch_all))
    metrics = pd.DataFrame([{"model": RL12, **rl_rates}, {"model": BRANCH, **br_rates}])

    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    metrics_path = outdir / "figure2_polished_metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    fig = plt.figure(figsize=(7.35, 6.35))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.03, 0.93], hspace=0.34, wspace=0.32)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    # A: HOMO-Gap contours.
    xlim = quantile_limits(train["gap"].to_numpy(), rl12["pred_gap"].to_numpy(), branch["pred_gap"].to_numpy(), lo=0.8, hi=99.0)
    ylim = quantile_limits(train["homo"].to_numpy(), rl12["pred_homo"].to_numpy(), branch["pred_homo"].to_numpy(), lo=0.8, hi=99.0)
    training_background(ax_a, train["gap"].to_numpy(), train["homo"].to_numpy(), xlim, ylim)
    add_target_box(ax_a, xlim, ylim, q["gap"]["q25"], q["homo"]["q50"], True, "target region")
    density_contours(ax_a, rl12["pred_gap"].to_numpy(), rl12["pred_homo"].to_numpy(), xlim, ylim, BLUE, (0.18, 0.38, 0.62))
    density_contours(ax_a, branch["pred_gap"].to_numpy(), branch["pred_homo"].to_numpy(), xlim, ylim, ORANGE, (0.18, 0.38, 0.62))
    ax_a.set_xlim(*xlim)
    ax_a.set_ylim(*ylim)
    ax_a.set_xlabel("Predicted gap (eV)")
    ax_a.set_ylabel("Predicted HOMO (eV)")
    ax_a.set_title("Low-gap / low-HOMO enrichment", loc="left", pad=5)
    style_axis(ax_a)
    panel_label(ax_a, "A")

    # B: Gap-SA contours.
    xlim_b = xlim
    ylim_b = quantile_limits(rl12["SA"].to_numpy(), branch["SA"].to_numpy(), lo=0.8, hi=98.8)
    add_target_box(ax_b, xlim_b, ylim_b, q["gap"]["q25"], 3.0, True, "synthesizable target")
    density_contours(ax_b, rl12["pred_gap"].to_numpy(), rl12["SA"].to_numpy(), xlim_b, ylim_b, BLUE, (0.18, 0.38, 0.62))
    density_contours(ax_b, branch["pred_gap"].to_numpy(), branch["SA"].to_numpy(), xlim_b, ylim_b, ORANGE, (0.18, 0.38, 0.62))
    ax_b.set_xlim(*xlim_b)
    ax_b.set_ylim(*ylim_b)
    ax_b.set_xlabel("Predicted gap (eV)")
    ax_b.set_ylabel("SA score")
    ax_b.set_title("Low-gap / synthesizability trade-off", loc="left", pad=5)
    style_axis(ax_b)
    panel_label(ax_b, "B")

    legend_items = [
        Line2D([0], [0], color=BLUE, lw=1.6, label=RL12),
        Line2D([0], [0], color=ORANGE, lw=1.6, label=BRANCH),
        Rectangle((0, 0), 1, 1, facecolor="#d0d0d0", edgecolor="none", alpha=0.55, label="Training density"),
        Rectangle((0, 0), 1, 1, facecolor=LIGHT_GREEN, edgecolor=GREEN, alpha=0.9, label="Target window"),
    ]
    ax_b.legend(handles=legend_items, frameon=False, loc="upper right", borderpad=0.2, handlelength=2.0)

    # C: success rates.
    success_labels = [
        "SA <= 3",
        "Gap <= train Q25",
        "Low Gap + SA <= 3",
        "Low Gap + Low HOMO + SA <= 3",
    ]
    paired_horizontal_bars(
        ax_c,
        success_labels,
        [rl_rates[k] for k in success_labels],
        [br_rates[k] for k in success_labels],
        92,
        "Candidate yield",
    )
    panel_label(ax_c, "C")

    # D: generation quality.
    quality_labels = ["Unique ratio", "Balanced OPV-like region"]
    paired_horizontal_bars(
        ax_d,
        quality_labels,
        [rl_rates[k] for k in quality_labels],
        [br_rates[k] for k in quality_labels],
        108,
        "Diversity and OPV-like balance",
    )
    ax_d.legend(frameon=False, loc="lower right")
    panel_label(ax_d, "D")

    fig.text(
        0.02,
        0.985,
        "Figure 2. GAT+Transformer+PPO enriches unique, synthesizable low-gap OPV candidates",
        ha="left",
        va="top",
        fontsize=10.6,
        fontweight="bold",
        color=TEXT,
    )
    fig.text(
        0.02,
        0.958,
        "Thresholds are defined from the OPV training set; generated sets are deduplicated before metric calculation.",
        ha="left",
        va="top",
        fontsize=7.6,
        color="#555555",
    )
    fig.subplots_adjust(top=0.90, left=0.09, right=0.985, bottom=0.075)

    png = outdir / "figure2_rl12_vs_branch_polished.png"
    pdf = outdir / "figure2_rl12_vs_branch_polished.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf, metrics_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--rl12-dedup", type=Path, required=True)
    parser.add_argument("--rl12-all", type=Path, required=True)
    parser.add_argument("--branch-dedup", type=Path, required=True)
    parser.add_argument("--branch-all", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()
    for path in make(args):
        print(f"[saved] {path}")


if __name__ == "__main__":
    main()
