#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import Draw


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.rename(columns={c: str(c).replace("\ufeff", "").strip() for c in df.columns}, inplace=True)
    return df


def pick_col(df: pd.DataFrame, *names: str) -> str | None:
    lower = {str(c).lower(): c for c in df.columns}
    for name in names:
        if name in df.columns:
            return name
        hit = lower.get(name.lower())
        if hit is not None:
            return hit
    return None


def as_float(value, default: float = np.nan) -> float:
    try:
        return float(value)
    except Exception:
        return default


def render_mol_card(
    smiles: str,
    props: dict[str, float],
    card_w: int = 360,
    mol_h: int = 240,
    text_h: int = 80,
) -> Image.Image:
    mol = Chem.MolFromSmiles(smiles)
    card = Image.new("RGB", (card_w, mol_h + text_h), (255, 255, 255))
    if mol is None:
        return card

    card.paste(Draw.MolToImage(mol, size=(card_w, mol_h)), (0, 0))
    draw = ImageDraw.Draw(card)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    text = "  ".join(f"{k}={v:.3g}" for k, v in props.items() if np.isfinite(v))
    lines: list[str] = []
    max_chars = 60
    while len(text) > max_chars and len(lines) < 2:
        cut = text.rfind(" ", 0, max_chars)
        if cut <= 0:
            cut = max_chars
        lines.append(text[:cut])
        text = text[cut:].lstrip()
    if text:
        lines.append(text)

    y0 = mol_h + 6
    for i, line in enumerate(lines[:3]):
        bbox = draw.textbbox((0, 0), line, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        draw.text(((card_w - w) // 2, y0 + i * (h + 2)), line, fill=(0, 0, 0), font=font)
    return card


def save_page(cards: list[Image.Image], out_dir: Path, page_idx: int, n_cols: int = 5, pad: int = 10) -> Path:
    if not cards:
        raise ValueError("No cards to save.")
    w, h = cards[0].size
    n_rows = math.ceil(len(cards) / n_cols)
    canvas = Image.new("RGB", (n_cols * w + (n_cols + 1) * pad, n_rows * h + (n_rows + 1) * pad), (255, 255, 255))
    for i, card in enumerate(cards):
        row = i // n_cols
        col = i % n_cols
        canvas.paste(card, (pad + col * (w + pad), pad + row * (h + pad)))
    out = out_dir / f"page_{page_idx:04d}.png"
    canvas.save(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="GraphDiT predicted CSV with smiles and pred_* columns.")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--top-n", type=int, default=1000)
    parser.add_argument("--page-size", type=int, default=20)
    parser.add_argument("--sa-threshold", type=float, default=5.0)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    mol_dir = outdir / "mols"
    mol_dir.mkdir(parents=True, exist_ok=True)

    df = clean_columns(pd.read_csv(args.input))
    smiles_col = pick_col(df, "smiles", "SMILES")
    if smiles_col is None:
        raise KeyError("Input CSV must contain a smiles column.")

    reward_col = pick_col(df, "reward", "common_score_rl12_formula", "common_score_pred_formula")
    if reward_col is None:
        raise KeyError("Input CSV must contain reward or common_score_rl12_formula.")

    sa_col = pick_col(df, "SA", "output_sas", "input_sas")
    if sa_col is None:
        df["SA"] = np.nan
        sa_col = "SA"

    df["smiles"] = df[smiles_col].astype(str)
    df["reward"] = pd.to_numeric(df[reward_col], errors="coerce")
    df["SA"] = pd.to_numeric(df[sa_col], errors="coerce")
    for col in ["pred_homo", "pred_gap", "pred_MolMR", "pred_LogP"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
    if "vgae_score" not in df.columns:
        df["vgae_score"] = np.nan
    if "selfies" not in df.columns:
        df["selfies"] = ""

    valid_rows = []
    seen: set[str] = set()
    for _, row in df.iterrows():
        mol = Chem.MolFromSmiles(str(row["smiles"]))
        if mol is None:
            continue
        can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        if can in seen:
            continue
        seen.add(can)
        rec = row.to_dict()
        rec["smiles"] = can
        valid_rows.append(rec)

    out = pd.DataFrame(valid_rows)
    out = out.sort_values("reward", ascending=False, na_position="last").reset_index(drop=True)
    if "index" not in out.columns:
        out.insert(0, "index", range(len(out)))

    top_n = min(int(args.top_n), len(out))
    img_page = [""] * len(out)
    img_tile = [-1] * len(out)
    cards: list[Image.Image] = []
    page_idx = 1

    for i, row in out.head(top_n).iterrows():
        props = {
            "homo": as_float(row.get("pred_homo")),
            "gap": as_float(row.get("pred_gap")),
            "MolMR": as_float(row.get("pred_MolMR")),
            "LogP": as_float(row.get("pred_LogP")),
            "SA": as_float(row.get("SA")),
            "Reward": as_float(row.get("reward")),
        }
        cards.append(render_mol_card(str(row["smiles"]), props))
        img_page[i] = f"mols/page_{page_idx:04d}.png"
        img_tile[i] = len(cards) - 1
        if len(cards) == int(args.page_size):
            save_page(cards, mol_dir, page_idx)
            for card in cards:
                card.close()
            cards.clear()
            page_idx += 1

    if cards:
        save_page(cards, mol_dir, page_idx)
        for card in cards:
            card.close()

    out["img_page"] = img_page
    out["img_tile"] = img_tile

    preferred = [
        "index",
        "selfies",
        "smiles",
        "SA",
        "pred_homo",
        "pred_gap",
        "pred_MolMR",
        "pred_LogP",
        "vgae_score",
        "reward",
        "img_page",
        "img_tile",
    ]
    remaining = [c for c in out.columns if c not in preferred]
    out = out[preferred + remaining]
    out.to_csv(outdir / "all_molecules.csv", index=False)

    sa_ok = out[pd.to_numeric(out["SA"], errors="coerce") < float(args.sa_threshold)].copy()
    sa_ok.to_csv(outdir / f"sa_lt_{int(args.sa_threshold)}.csv", index=False)

    n_pages = math.ceil(top_n / int(args.page_size)) if top_n else 0
    print(f"Wrote {outdir / 'all_molecules.csv'}")
    print(f"Wrote {n_pages} molecule grid pages to {mol_dir}")
    print(f"Wrote {outdir / f'sa_lt_{int(args.sa_threshold)}.csv'}")


if __name__ == "__main__":
    main()
