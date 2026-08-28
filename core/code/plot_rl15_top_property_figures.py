#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scipy.stats import gaussian_kde
except Exception:
    gaussian_kde = None


PROPS = [
    ("homo", "pred_homo", "HOMO (eV)", "(c) Distribution of HOMO", "figure_c_homo.png", "lower"),
    ("gap", "pred_gap", "Gap (eV)", "(d) Distribution of Gap", "figure_d_gap.png", "lower"),
    ("MolMR", "pred_MolMR", "MolMR (a.u.)", "(e) Distribution of MolMR", "figure_e_molmr.png", "higher"),
    ("LogP", "pred_LogP", "LogP", "(f) Distribution of LogP", "figure_f_logp.png", "higher"),
]
WEIGHTS = {"homo": -0.35, "gap": -0.35, "MolMR": 0.20, "LogP": 0.10}

TRAIN_COLOR = "#1f77b4"
RL_COLOR = "#d62728"
DPI = 300

mpl.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "legend.fontsize": 10.5,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "axes.linewidth": 1.2,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
    }
)


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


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


def clean_training(path: Path) -> pd.DataFrame:
    train = pd.read_csv(path)
    out = pd.DataFrame()
    for prop, _, _, _, _, _ in PROPS:
        if prop not in train.columns:
            raise SystemExit(f"Training CSV missing column: {prop}")
        out[prop] = numeric(train[prop])
    return out.dropna().copy()


def clean_generated(path: Path) -> pd.DataFrame:
    gen = pd.read_csv(path)
    required = ["smiles", *[col for _, col, *_ in PROPS]]
    missing = [col for col in required if col not in gen.columns]
    if missing:
        raise SystemExit(f"Generated CSV missing columns: {missing}")

    gen = gen.dropna(subset=["smiles"]).drop_duplicates("smiles", keep="first").copy()
    for prop, col, *_ in PROPS:
        gen[prop] = numeric(gen[col])
    if "reward" in gen.columns:
        gen["reward"] = numeric(gen["reward"])
    else:
        gen["reward"] = np.nan
    return gen.dropna(subset=[prop for prop, *_ in PROPS]).copy()


def raw_sample_counts(path: Path | None) -> dict[str, float]:
    if path is None:
        return {"raw_generated_rows": math.nan, "raw_invalid_rows": math.nan, "duplicate_canonical_rows": math.nan}
    try:
        from rdkit import Chem, RDLogger
    except Exception:
        df = pd.read_csv(path)
        return {
            "raw_generated_rows": int(len(df)),
            "raw_invalid_rows": math.nan,
            "duplicate_canonical_rows": math.nan,
        }

    RDLogger.DisableLog("rdApp.*")
    df = pd.read_csv(path)
    smiles_col = "smiles" if "smiles" in df.columns else str(df.columns[0])
    seen: set[str] = set()
    invalid = 0
    duplicate = 0

    for raw in df[smiles_col]:
        smi = "" if pd.isna(raw) else str(raw).strip()
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None:
            invalid += 1
            continue
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        if canonical in seen:
            duplicate += 1
            continue
        seen.add(canonical)

    return {
        "raw_generated_rows": int(len(df)),
        "raw_invalid_rows": int(invalid),
        "duplicate_canonical_rows": int(duplicate),
    }


def add_common_score(
    gen: pd.DataFrame,
    means: dict[str, float],
    stds: dict[str, float],
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    out = gen.copy()
    weights = weights or WEIGHTS
    score = pd.Series(0.0, index=out.index, dtype=float)
    for prop, *_ in PROPS:
        z = (out[prop] - means[prop]) / stds[prop]
        out[f"{prop}_contrib"] = weights[prop] * z
        score += out[f"{prop}_contrib"]
    out["common_score_pred_formula"] = score
    return out


def select_scope(gen: pd.DataFrame, scope: str, dataset_label: str) -> pd.DataFrame:
    sort_cols = ["common_score_pred_formula"]
    ascending = [False]
    if "reward" in gen.columns and gen["reward"].notna().any():
        sort_cols.append("reward")
        ascending.append(False)
    ranked = gen.sort_values(sort_cols, ascending=ascending, na_position="last", kind="mergesort").copy()
    if scope == "AllValid":
        selected = ranked.copy()
    elif scope == "Top1000":
        selected = ranked.head(1000).copy()
    elif scope == "Top10pct":
        selected = ranked.head(max(1, math.ceil(len(ranked) * 0.10))).copy()
    else:
        raise ValueError(scope)
    selected.insert(0, "rank_by_pred_common_score", np.arange(1, len(selected) + 1))
    selected.insert(0, "scope", scope)
    selected.insert(0, "dataset", dataset_label)
    return selected


def edges_for(train_vals: np.ndarray, gen_vals: np.ndarray, bins: int = 50) -> np.ndarray:
    vals = np.concatenate([train_vals, gen_vals])
    lo = float(np.percentile(vals, 0.5))
    hi = float(np.percentile(vals, 99.5))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        lo = float(np.nanmin(vals))
        hi = float(np.nanmax(vals))
    span = hi - lo
    margin = (span if span > 0 else max(abs(hi), 1.0)) * 0.10
    return np.linspace(lo - margin, hi + margin, bins)


def kde(vals: np.ndarray, grid: np.ndarray) -> np.ndarray | None:
    vals = vals[np.isfinite(vals)]
    if len(vals) < 3 or float(np.nanstd(vals)) <= 0:
        return None
    if gaussian_kde is not None:
        try:
            return gaussian_kde(vals)(grid)
        except Exception:
            pass
    counts, bin_edges = np.histogram(vals, bins=70, range=(grid[0], grid[-1]), density=True)
    centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    x = np.arange(-8, 9, dtype=float)
    kernel = np.exp(-0.5 * (x / 2.0) ** 2)
    kernel /= kernel.sum()
    smooth = np.convolve(counts, kernel, mode="same")
    return np.interp(grid, centers, smooth, left=0.0, right=0.0)


def plot_property(
    train: pd.DataFrame,
    selected: pd.DataFrame,
    prop: str,
    xlabel: str,
    title: str,
    out: Path,
    dataset_label: str,
) -> None:
    train_vals = train[prop].to_numpy(float)
    gen_vals = selected[prop].to_numpy(float)
    edges = edges_for(train_vals, gen_vals)
    grid = np.linspace(edges[0], edges[-1], 512)

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.hist(train_vals, bins=edges, density=True, alpha=0.42, color=TRAIN_COLOR, edgecolor="none", label="Training all")
    ax.hist(gen_vals, bins=edges, density=True, alpha=0.42, color=RL_COLOR, edgecolor="none", label=f"{dataset_label} selected")

    for vals, color, label in [(train_vals, TRAIN_COLOR, "Training KDE"), (gen_vals, RL_COLOR, f"{dataset_label} KDE")]:
        curve = kde(vals, grid)
        if curve is not None:
            ax.plot(grid, curve, color=color, linewidth=2.0, label=label)

    ax.axvline(np.median(train_vals), color=TRAIN_COLOR, linestyle="--", linewidth=2.0, label="Training median")
    ax.axvline(np.median(gen_vals), color=RL_COLOR, linestyle="-.", linewidth=2.0, label=f"{dataset_label} median")
    ax.set_xlim(float(edges[0]), float(edges[-1]))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.set_title(f"{title} - {dataset_label} vs training")
    ax.grid(True, axis="y", alpha=0.15)
    ax.legend(frameon=False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def plot_four_panel(train: pd.DataFrame, selected: pd.DataFrame, out: Path, dataset_label: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for ax, (prop, _, xlabel, title, _, _) in zip(axes.flat, PROPS):
        train_vals = train[prop].to_numpy(float)
        gen_vals = selected[prop].to_numpy(float)
        edges = edges_for(train_vals, gen_vals)
        grid = np.linspace(edges[0], edges[-1], 512)
        ax.hist(train_vals, bins=edges, density=True, alpha=0.35, color=TRAIN_COLOR, edgecolor="none", label="Training all")
        ax.hist(gen_vals, bins=edges, density=True, alpha=0.40, color=RL_COLOR, edgecolor="none", label=f"{dataset_label} selected")
        for vals, color in [(train_vals, TRAIN_COLOR), (gen_vals, RL_COLOR)]:
            curve = kde(vals, grid)
            if curve is not None:
                ax.plot(grid, curve, color=color, linewidth=2.0)
        ax.axvline(np.median(train_vals), color=TRAIN_COLOR, linestyle="--", linewidth=1.7)
        ax.axvline(np.median(gen_vals), color=RL_COLOR, linestyle="-.", linewidth=1.7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.15)
    axes.flat[0].legend(frameon=False)
    fig.suptitle(f"{dataset_label} selected molecules vs training-all four-target distributions", y=0.995, fontsize=15)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def plot_tradeoff(train: pd.DataFrame, selected: pd.DataFrame, out: Path, dataset_label: str) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    train_sample = train.sample(min(len(train), 12000), random_state=15)
    ax.scatter(
        train_sample["homo"],
        train_sample["gap"],
        s=8,
        color="#9aa0a6",
        alpha=0.18,
        linewidths=0,
        label="Training all",
    )
    sc = ax.scatter(
        selected["homo"],
        selected["gap"],
        c=selected["common_score_pred_formula"],
        cmap="viridis",
        s=28,
        alpha=0.88,
        linewidths=0.2,
        edgecolors="white",
        label=f"{dataset_label} selected",
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("common_score_pred_formula")
    ax.set_xlabel("HOMO (eV)")
    ax.set_ylabel("Gap (eV)")
    ax.set_title(f"HOMO-GAP trade-off: {dataset_label} selected vs training all")
    ax.grid(True, alpha=0.18)
    ax.legend(frameon=False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def plot_contrib(selected: pd.DataFrame, out: Path, dataset_label: str) -> pd.DataFrame:
    rows = []
    for stat in ["mean", "median"]:
        agg = selected[[f"{prop}_contrib" for prop, *_ in PROPS]].agg(stat)
        row = {"dataset": dataset_label, "scope": selected["scope"].iloc[0], "stat": stat}
        for prop, *_ in PROPS:
            row[f"{prop}_contrib"] = float(agg[f"{prop}_contrib"])
        row["common_score_total"] = sum(row[f"{prop}_contrib"] for prop, *_ in PROPS)
        for prop, *_ in PROPS:
            row[f"mean_{prop}"] = float(selected[prop].mean())
        rows.append(row)
    contrib = pd.DataFrame(rows)

    x = np.arange(len(PROPS))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for offset, stat, color in [(-width / 2, "mean", "#4c78a8"), (width / 2, "median", "#f58518")]:
        row = contrib[contrib["stat"].eq(stat)].iloc[0]
        vals = [row[f"{prop}_contrib"] for prop, *_ in PROPS]
        ax.bar(x + offset, vals, width=width, label=stat, color=color)
    ax.axhline(0, color="#333333", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([prop for prop, *_ in PROPS])
    ax.set_ylabel("Contribution to common score")
    ax.set_title(f"{dataset_label} {selected['scope'].iloc[0]} common-score contribution decomposition")
    ax.grid(True, axis="y", alpha=0.15)
    ax.legend(frameon=False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return contrib


def plot_achievement(
    selected: pd.DataFrame,
    means: dict[str, float],
    stds: dict[str, float],
    out: Path,
    dataset_label: str,
) -> pd.DataFrame:
    rows = []
    values = []
    labels = []
    colors = []
    for prop, _, _, _, _, direction in PROPS:
        model_mean = float(selected[prop].mean())
        if direction == "lower":
            z = (means[prop] - model_mean) / stds[prop]
            direction_label = "lower_better"
        else:
            z = (model_mean - means[prop]) / stds[prop]
            direction_label = "higher_better"
        values.append(z)
        labels.append(prop)
        colors.append("#2ca02c" if z >= 0 else "#d62728")
        rows.append(
            {
                "scope": selected["scope"].iloc[0],
                "dataset": dataset_label,
                "property": prop,
                "direction": direction_label,
                "training_all_mean": means[prop],
                "model_mean": model_mean,
                "training_all_std": stds[prop],
                "target_improvement_z": z,
                "interpretation": "better_than_training_all" if z >= 0 else "worse_than_training_all",
            }
        )

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.bar(labels, values, color=colors, alpha=0.88)
    ax.axhline(0, color="#333333", linewidth=1.0)
    ax.set_ylabel("Improvement vs training all (z-score)")
    ax.set_title(f"{dataset_label} {selected['scope'].iloc[0]} simple target achievement")
    ax.grid(True, axis="y", alpha=0.15)
    for idx, val in enumerate(values):
        va = "bottom" if val >= 0 else "top"
        ax.text(idx, val + (0.03 if val >= 0 else -0.03), f"{val:.2f}", ha="center", va=va, fontsize=11)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return pd.DataFrame(rows)


def stats_for_scope(
    train: pd.DataFrame,
    selected: pd.DataFrame,
    means: dict[str, float],
    dataset_label: str,
) -> pd.DataFrame:
    rows = []
    for prop, *_ in PROPS:
        for scope, dataset, vals in [
            ("TrainingAll", "training_all", train[prop]),
            (selected["scope"].iloc[0], dataset_label, selected[prop]),
        ]:
            qs = vals.quantile([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
            mean = float(vals.mean())
            median = float(qs.loc[0.50])
            rows.append(
                {
                    "scope": scope,
                    "dataset": dataset,
                    "property": prop,
                    "n": int(vals.shape[0]),
                    "mean": mean,
                    "std": float(vals.std(ddof=1)),
                    "min": float(vals.min()),
                    "q05": float(qs.loc[0.05]),
                    "q10": float(qs.loc[0.10]),
                    "q25": float(qs.loc[0.25]),
                    "median": median,
                    "q75": float(qs.loc[0.75]),
                    "q90": float(qs.loc[0.90]),
                    "q95": float(qs.loc[0.95]),
                    "max": float(vals.max()),
                    "training_all_mean": means[prop],
                    "delta_mean_vs_training_all": mean - means[prop],
                    "training_all_median": float(train[prop].median()),
                    "delta_median_vs_training_all": median - float(train[prop].median()),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen-csv", required=True)
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--dataset-label", default="rl_15")
    parser.add_argument("--file-prefix", default=None)
    parser.add_argument("--raw-samples-csv", default=None)
    parser.add_argument(
        "--weights",
        nargs=4,
        type=float,
        metavar=("HOMO", "GAP", "MOLMR", "LOGP"),
        help="Unsigned common-score weights in homo gap MolMR LogP order. HOMO/GAP are minimized.",
    )
    args = parser.parse_args()
    dataset_label = args.dataset_label
    file_prefix = args.file_prefix or dataset_label.lower()

    train = clean_training(Path(args.train_csv))
    means = {prop: float(train[prop].mean()) for prop, *_ in PROPS}
    stds = {prop: float(train[prop].std(ddof=1)) for prop, *_ in PROPS}
    gen = add_common_score(clean_generated(Path(args.gen_csv)), means, stds, signed_weights(args.weights))
    raw_counts = raw_sample_counts(Path(args.raw_samples_csv)) if args.raw_samples_csv else {
        "raw_generated_rows": int(pd.read_csv(args.gen_csv, usecols=["smiles"]).shape[0]),
        "raw_invalid_rows": math.nan,
        "duplicate_canonical_rows": math.nan,
    }
    raw_generated_rows = int(raw_counts["raw_generated_rows"])

    outdir = Path(args.outdir)
    table_dir = outdir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    selected_parts = []
    stats_parts = []
    contrib_parts = []
    achievement_parts = []
    metadata = []

    generation_summary = {
        "dataset": dataset_label,
        "raw_samples_csv": str(Path(args.raw_samples_csv).resolve()) if args.raw_samples_csv else "",
        "property_csv": str(Path(args.gen_csv).resolve()),
        "raw_generated_rows": raw_generated_rows,
        "raw_invalid_rows": raw_counts["raw_invalid_rows"],
        "duplicate_canonical_rows": raw_counts["duplicate_canonical_rows"],
        "valid_unique_property_rows": int(len(gen)),
        "invalid_duplicate_or_dropped_rows": int(raw_generated_rows - len(gen)),
    }
    pd.DataFrame([generation_summary]).to_csv(table_dir / f"{file_prefix}_generation_summary.csv", index=False)

    for scope, scope_dir in [("AllValid", "all_valid"), ("Top1000", "top1000"), ("Top10pct", "top10pct")]:
        selected = select_scope(gen, scope, dataset_label)
        selected_parts.append(selected)
        metadata.append(
            {
                "dataset": dataset_label,
                "scope": scope,
                "source_csv": str(Path(args.gen_csv).resolve()),
                "raw_rows": raw_generated_rows,
                "unique_smiles_rows_used": int(len(gen)),
                "selected_rows": int(len(selected)),
                "selection": (
                    "all valid unique molecules sorted by common_score_pred_formula"
                    if scope == "AllValid"
                    else "sorted by common_score_pred_formula using training-all means/stds; tie-break reward descending when available"
                ),
            }
        )

        scope_out = outdir / scope_dir
        for prop, _, xlabel, title, filename, _ in PROPS:
            plot_property(train, selected, prop, xlabel, title, scope_out / filename, dataset_label)
        plot_four_panel(train, selected, scope_out / "four_target_distribution_panel.png", dataset_label)
        plot_tradeoff(train, selected, scope_out / "homo_gap_tradeoff_scatter.png", dataset_label)
        contrib_parts.append(plot_contrib(selected, scope_out / "common_score_contribution_decomposition.png", dataset_label))
        achievement_parts.append(plot_achievement(selected, means, stds, scope_out / "simple_target_achievement.png", dataset_label))
        stats_parts.append(stats_for_scope(train, selected, means, dataset_label))

    selected_all = pd.concat(selected_parts, ignore_index=True)
    selected_cols = [
        "dataset",
        "scope",
        "rank_by_pred_common_score",
        "selfies",
        "smiles",
        "SA",
        "reward",
        "common_score_pred_formula",
        "pred_homo",
        "pred_gap",
        "pred_MolMR",
        "pred_LogP",
        "rdkit_LogP",
        "rdkit_MolMR",
        "heavy_atoms",
        "NLL",
        "SMILES_state",
        "original_smiles",
        "reinvent_score",
    ]
    for col in selected_cols:
        if col not in selected_all.columns:
            selected_all[col] = np.nan
    selected_all[selected_cols].to_csv(table_dir / f"{file_prefix}_selected_top_molecules.csv", index=False)
    pd.DataFrame(metadata).to_csv(table_dir / f"{file_prefix}_selection_metadata.csv", index=False)
    pd.concat(stats_parts, ignore_index=True).drop_duplicates(
        ["scope", "dataset", "property"], keep="first"
    ).to_csv(table_dir / f"{file_prefix}_four_target_property_stats_vs_training_all.csv", index=False)
    pd.concat(contrib_parts, ignore_index=True).to_csv(
        table_dir / f"{file_prefix}_common_score_contribution_decomposition.csv", index=False
    )
    pd.concat(achievement_parts, ignore_index=True).to_csv(
        table_dir / f"{file_prefix}_simple_target_achievement_vs_training_all.csv", index=False
    )

    print(f"Wrote {dataset_label} top property figures to {outdir}")
    print(pd.DataFrame(metadata).to_string(index=False))


if __name__ == "__main__":
    main()
