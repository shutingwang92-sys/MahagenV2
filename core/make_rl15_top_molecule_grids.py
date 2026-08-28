#!/usr/bin/env python
import argparse
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw


def canonical_smiles(smiles: str):
    if not isinstance(smiles, str) or not smiles.strip():
        return None, None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    return Chem.MolToSmiles(mol, canonical=True), mol


def fmt(value, digits=3):
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "NA"


def make_grid(rows, out_png: Path, mols_per_row=5, sub_img_size=(340, 280)):
    mols = []
    legends = []
    for _, row in rows.iterrows():
        mol = Chem.MolFromSmiles(row["canonical_smiles"])
        if mol is None:
            continue
        mols.append(mol)
        legends.append(
            "\n".join(
                [
                    f"#{int(row['rank'])}  R={fmt(row['reward'])}",
                    f"HOMO={fmt(row['pred_homo'])}  GAP={fmt(row['pred_gap'])}",
                    f"MR={fmt(row['pred_MolMR'], 1)}  LogP={fmt(row['pred_LogP'])}",
                    f"Novel={'Y' if bool(row['is_novel_vs_train']) else 'N'}",
                ]
            )
        )

    img = Draw.MolsToGridImage(
        mols,
        molsPerRow=mols_per_row,
        subImgSize=sub_img_size,
        legends=legends,
        useSVG=False,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_png))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen-csv", required=True)
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--top-n", type=int, default=100)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    gen = pd.read_csv(args.gen_csv)
    train = pd.read_csv(args.train_csv)

    if "smiles" not in gen.columns:
        raise SystemExit("Generated CSV must contain a smiles column.")
    if "smiles" not in train.columns:
        raise SystemExit("Training CSV must contain a smiles column.")
    if "reward" not in gen.columns:
        raise SystemExit("Generated CSV must contain a reward column.")

    train_cans = set()
    for smi in train["smiles"].dropna():
        can, _ = canonical_smiles(smi)
        if can:
            train_cans.add(can)

    records = []
    for _, row in gen.iterrows():
        can, mol = canonical_smiles(row.get("smiles"))
        if can is None or mol is None:
            continue
        rec = row.to_dict()
        rec["canonical_smiles"] = can
        rec["heavy_atoms"] = mol.GetNumHeavyAtoms()
        rec["is_novel_vs_train"] = can not in train_cans
        records.append(rec)

    clean = pd.DataFrame(records)
    clean = clean.sort_values("reward", ascending=False)
    clean = clean.drop_duplicates("canonical_smiles", keep="first").reset_index(drop=True)
    clean.insert(0, "rank", range(1, len(clean) + 1))

    top = clean.head(args.top_n).copy()
    top.to_csv(outdir / f"rl15_top{args.top_n}_molecules.csv", index=False)

    top20 = top.head(20)
    make_grid(top20, outdir / "rl15_top20_reward_molecules.png")

    novel20 = clean[clean["is_novel_vs_train"]].head(20)
    make_grid(novel20, outdir / "rl15_top20_novel_reward_molecules.png")
    novel20.to_csv(outdir / "rl15_top20_novel_reward_molecules.csv", index=False)

    pages_dir = outdir / "top100_pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    page_size = 25
    for start in range(0, min(args.top_n, len(top)), page_size):
        end = min(start + page_size, len(top))
        make_grid(
            top.iloc[start:end],
            pages_dir / f"rl15_top{args.top_n}_page_{start // page_size + 1:02d}.png",
        )

    summary = {
        "valid_canonical_unique_generated": len(clean),
        f"top{args.top_n}_novel_count": int(top["is_novel_vs_train"].sum()),
        f"top{args.top_n}_novel_ratio": float(top["is_novel_vs_train"].mean()),
        "top20_reward_min": float(top20["reward"].min()),
        "top20_reward_max": float(top20["reward"].max()),
        "top20_gap_mean": float(top20["pred_gap"].mean()),
        "top20_homo_mean": float(top20["pred_homo"].mean()),
        "top20_MolMR_mean": float(top20["pred_MolMR"].mean()),
        "top20_LogP_mean": float(top20["pred_LogP"].mean()),
    }
    pd.Series(summary).to_csv(outdir / "rl15_top_molecule_grid_summary.csv", header=["value"])

    print(f"Wrote top molecule figures to {outdir}")
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
