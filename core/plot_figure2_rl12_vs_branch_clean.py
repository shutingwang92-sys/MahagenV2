#!/usr/bin/env python3
"""Clean, compact Figure 2 candidate for the paper."""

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
BLUE = "#2b6cb0"
ORANGE = "#c95f0a"
GREEN = "#2f7d32"
GREEN_FILL = "#eaf4ea"
GRAY = "#8f8f8f"
TEXT = "#222222"
GRID = "#e8e8e8"


mpl.rcParams.update(
    {
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.titlesize": 9.6,
        "axes.labelsize": 8.8,
        "legend.fontsize": 7.4,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#2f2f2f",
    }
)


def read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    df.rename(columns={c: c.replace("\ufeff", "").strip() for c in df.columns}, inplace=True)
    return df


def num(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)


def finite(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        out[col] = num(out, col)
    return out.dropna(subset=cols)


def smooth2d(h: np.ndarray, passes: int = 3) -> np.ndarray:
    kernel = np.array([1, 4, 6, 4, 1], dtype=float)
    kernel /= kernel.sum()
    out = h.astype(float)
    for _ in range(passes):
        out = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), 0, out)
        out = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), 1, out)
    return out


def qlim(*arrays: np.ndarray, lo: float = 0.8, hi: float = 99.0) -> tuple[float, float]:
    vals = np.concatenate([np.asarray(a, dtype=float) for a in arrays])
    return float(np.percentile(vals, lo)), float(np.percentile(vals, hi))


def density_image(ax: plt.Axes, x: np.ndarray, y: np.ndarray, xlim, ylim) -> None:
    hist, xe, ye = np.histogram2d(x, y, bins=120, range=[xlim, ylim], density=True)
    z = smooth2d(hist, passes=3).T
    nz = z[z > 0]
    vmax = np.percentile(nz, 99.3) if len(nz) else 1
    ax.imshow(
        z,
        origin="lower",
        extent=[xe[0], xe[-1], ye[0], ye[-1]],
        aspect="auto",
        cmap="Greys",
        alpha=0.26,
        vmin=0,
        vmax=vmax,
        interpolation="bilinear",
        zorder=0,
    )


def density_lines(ax: plt.Axes, x: np.ndarray, y: np.ndarray, xlim, ylim, color: str) -> None:
    hist, xe, ye = np.histogram2d(x, y, bins=105, range=[xlim, ylim], density=True)
    z = smooth2d(hist, passes=4).T
    zmax = float(z.max())
    if zmax <= 0:
        return
    xx = (xe[:-1] + xe[1:]) / 2
    yy = (ye[:-1] + ye[1:]) / 2
    ax.contour(
        xx,
        yy,
        z,
        levels=[zmax * 0.18, zmax * 0.36, zmax * 0.58],
        colors=color,
        linewidths=[1.05, 1.25, 1.45],
        alpha=0.96,
        zorder=3,
    )


def style(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def rates(df: pd.DataFrame, q: dict[str, dict[str, float]], unique_ratio: float) -> dict[str, float]:
    h = num(df, "pred_homo")
    g = num(df, "pred_gap")
    m = num(df, "pred_MolMR")
    l = num(df, "pred_LogP")
    sa = num(df, "SA")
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
        "Synthesizable": float(synth.mean() * 100),
        "Low gap": float(low_gap.mean() * 100),
        "Low gap + synthesizable": float((low_gap & synth).mean() * 100),
        "Low gap + low HOMO + synthesizable": float((low_gap & low_homo & synth).mean() * 100),
        "Unique": float(unique_ratio * 100),
        "OPV-like balance": float(balanced.mean() * 100),
    }


def bar_pair(ax: plt.Axes, y: float, label: str, blue: float, orange: float, xmax: float) -> None:
    h = 0.28
    ax.barh(y - h / 2, blue, height=h, color=BLUE)
    ax.barh(y + h / 2, orange, height=h, color=ORANGE)
    ax.text(blue + xmax * 0.012, y - h / 2, f"{blue:.1f}", va="center", ha="left", fontsize=7.0, color=TEXT)
    ax.text(orange + xmax * 0.012, y + h / 2, f"{orange:.1f}", va="center", ha="left", fontsize=7.0, color=TEXT)
    ax.text(-xmax * 0.02, y, label, va="center", ha="right", fontsize=7.6, color=TEXT)


def make(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    train = finite(read_csv(args.train), ["homo", "gap", "MolMR", "LogP"])
    rl12 = finite(read_csv(args.rl12_dedup), ["pred_homo", "pred_gap", "pred_MolMR", "pred_LogP", "SA"])
    branch = finite(read_csv(args.branch_dedup), ["pred_homo", "pred_gap", "pred_MolMR", "pred_LogP", "SA"])
    rl12_all = read_csv(args.rl12_all)
    branch_all = read_csv(args.branch_all)

    q = {
        prop: {
            "q25": float(train[prop].quantile(0.25)),
            "q50": float(train[prop].quantile(0.50)),
            "q75": float(train[prop].quantile(0.75)),
        }
        for prop in ["homo", "gap", "MolMR", "LogP"]
    }
    r1 = rates(rl12, q, len(rl12) / len(rl12_all))
    r2 = rates(branch, q, len(branch) / len(branch_all))
    metric_df = pd.DataFrame([{"model": RL12, **r1}, {"model": BRANCH, **r2}])

    args.outdir.mkdir(parents=True, exist_ok=True)
    csv_path = args.outdir / "figure2_clean_metrics.csv"
    metric_df.to_csv(csv_path, index=False)

    fig = plt.figure(figsize=(7.15, 4.65))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.10, 0.92], wspace=0.36)
    ax_map = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1])

    xlim = qlim(train["gap"].to_numpy(), rl12["pred_gap"].to_numpy(), branch["pred_gap"].to_numpy())
    ylim = qlim(train["homo"].to_numpy(), rl12["pred_homo"].to_numpy(), branch["pred_homo"].to_numpy())

    density_image(ax_map, train["gap"].to_numpy(), train["homo"].to_numpy(), xlim, ylim)
    ax_map.add_patch(
        Rectangle(
            (xlim[0], ylim[0]),
            q["gap"]["q25"] - xlim[0],
            q["homo"]["q50"] - ylim[0],
            facecolor=GREEN_FILL,
            edgecolor=GREEN,
            linewidth=0.9,
            zorder=1,
        )
    )
    ax_map.axvline(q["gap"]["q25"], color="#333333", lw=0.85, ls=(0, (4, 3)), zorder=2)
    ax_map.axhline(q["homo"]["q50"], color="#333333", lw=0.85, ls=(0, (4, 3)), zorder=2)
    density_lines(ax_map, rl12["pred_gap"].to_numpy(), rl12["pred_homo"].to_numpy(), xlim, ylim, BLUE)
    density_lines(ax_map, branch["pred_gap"].to_numpy(), branch["pred_homo"].to_numpy(), xlim, ylim, ORANGE)

    ax_map.set_xlim(*xlim)
    ax_map.set_ylim(*ylim)
    ax_map.set_xlabel("Predicted gap (eV)")
    ax_map.set_ylabel("Predicted HOMO (eV)")
    ax_map.set_title("A  Low-gap / low-HOMO design window", loc="left", pad=5, fontweight="bold")
    ax_map.text(
        xlim[0] + 0.05 * (xlim[1] - xlim[0]),
        ylim[0] + 0.08 * (ylim[1] - ylim[0]),
        "target\nwindow",
        color=GREEN,
        fontsize=7.2,
        ha="left",
        va="bottom",
    )
    style(ax_map)
    ax_map.legend(
        handles=[
            Line2D([0], [0], color=BLUE, lw=1.4, label=RL12),
            Line2D([0], [0], color=ORANGE, lw=1.4, label=BRANCH),
            Rectangle((0, 0), 1, 1, facecolor="#cfcfcf", edgecolor="none", alpha=0.55, label="Training density"),
        ],
        frameon=False,
        loc="upper right",
        borderpad=0.2,
        handlelength=1.9,
    )

    metrics = [
        ("Unique", "Unique"),
        ("SA <= 3", "Synthesizable"),
        ("Gap <= train Q25", "Low gap"),
        ("Gap + SA", "Low gap + synthesizable"),
        ("Gap + HOMO + SA", "Low gap + low HOMO + synthesizable"),
        ("4-property IQR", "OPV-like balance"),
    ]
    y = np.arange(len(metrics))
    xmax = 108.0
    for yi, (label, key) in zip(y, metrics):
        bar_pair(ax_bar, float(yi), label, r1[key], r2[key], xmax)
    ax_bar.set_ylim(-0.6, len(metrics) - 0.4)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(-18, xmax)
    ax_bar.set_yticks([])
    ax_bar.set_xlabel("Rate (%)")
    ax_bar.set_title("B  Candidate yield and quality", loc="left", pad=5, fontweight="bold")
    ax_bar.grid(True, axis="x", color=GRID, linewidth=0.55)
    ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["left"].set_visible(False)
    ax_bar.legend(
        handles=[
            Rectangle((0, 0), 1, 1, facecolor=BLUE, label=RL12),
            Rectangle((0, 0), 1, 1, facecolor=ORANGE, label=BRANCH),
        ],
        frameon=False,
        loc="lower right",
        borderpad=0.2,
    )

    fig.text(
        0.02,
        0.975,
        "Figure 2. GAT+Transformer+PPO increases the yield of unique, synthesizable low-gap OPV candidates",
        ha="left",
        va="top",
        fontsize=9.7,
        fontweight="bold",
        color=TEXT,
    )
    fig.text(
        0.02,
        0.94,
        "Thresholds use the OPV training-set distribution; generated molecules are deduplicated before metric calculation.",
        ha="left",
        va="top",
        fontsize=7.1,
        color="#555555",
    )
    fig.subplots_adjust(top=0.87, left=0.09, right=0.985, bottom=0.12)

    png = args.outdir / "figure2_rl12_vs_branch_clean.png"
    pdf = args.outdir / "figure2_rl12_vs_branch_clean.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf, csv_path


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
