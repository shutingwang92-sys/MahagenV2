#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyze generated SELFIES (Safe Deduplication, Top-N Render & Extreme OOM Safe Version)
"""
from __future__ import annotations
import torch
import gc
import tempfile
import glob
import shutil

# === 终极黑魔法：强行把 torch.load 的 weights_only 默认设为 False ===
_original_load = torch.load
def _patched_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = _patched_load
# ====================================================================
import argparse
import numpy as np
torch.serialization.add_safe_globals([argparse.Namespace, np.core.multiarray._reconstruct, np.ndarray])
import os, sys, json, math, re
from typing import Optional, Dict
import numbers

PROJECT_ROOT_FOR_IMPORT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if sys.path[0] != PROJECT_ROOT_FOR_IMPORT:
    sys.path.insert(0, PROJECT_ROOT_FOR_IMPORT)

import pandas as pd
import selfies as sf
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image, ImageDraw, ImageFont

from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem import rdMolDescriptors as rdmd
from rdkit.Chem import Crippen

# --- Import your reward class (in repo root) ---
from reward_multiobjective import MultiObjectiveReward, MultiObjConfig

# ---------------- SA score (approx of Ertl) -----------------
def _fragment_score(mol: Chem.Mol) -> float:
    fr_benz = rdmd.CalcNumAromaticRings(mol)
    fr_aliph = rdmd.CalcNumAliphaticRings(mol)
    fr_bridge = rdmd.CalcNumBridgeheadAtoms(mol)
    fr_spiro = rdmd.CalcNumSpiroAtoms(mol)
    n_rings = fr_benz + fr_aliph
    return 0.3 * n_rings + 0.5 * fr_benz + 0.5 * fr_bridge + 0.4 * fr_spiro

def _complexity_penalty(mol: Chem.Mol) -> float:
    n_atoms = mol.GetNumHeavyAtoms()
    n_chiral = rdmd.CalcNumAtomStereoCenters(mol)
    n_bridge = rdmd.CalcNumBridgeheadAtoms(mol)
    n_spiro  = rdmd.CalcNumSpiroAtoms(mol)
    if hasattr(rdmd, "CalcNumFusedRings"):
        n_fused = rdmd.CalcNumFusedRings(mol)
    else:
        ri = mol.GetRingInfo()
        n_rings_local = ri.NumRings()
        if hasattr(ri, "NumRingSystems"):
            ring_systems = ri.NumRingSystems()
        else:
            try:
                ring_systems = len({frozenset(r) for r in ri.BondRings()})
            except Exception:
                ring_systems = 1 if n_rings_local > 0 else 0
        n_fused = max(0, n_rings_local - ring_systems)
    n_rings = rdmd.CalcNumRings(mol)
    return (0.007 * n_atoms ** 1.3
            + 0.3 * n_chiral
            + 0.5 * n_bridge
            + 0.4 * n_spiro
            + 0.25 * n_fused
            + 0.1 * max(0, n_rings - 3))

def _stereo_penalty(mol: Chem.Mol) -> float:
    return 0.2 * rdmd.CalcNumAtomStereoCenters(mol)

def synthetic_accessibility_score(mol: Chem.Mol) -> float:
    if mol is None:
        return 10.0
    n_atoms = mol.GetNumHeavyAtoms()
    size_term = 0.02 * max(0, n_atoms - 10)
    frag = _fragment_score(mol)
    comp = _complexity_penalty(mol)
    stereo = _stereo_penalty(mol)
    hetero = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() not in (6, 1))
    hetero_term = -0.02 * min(hetero, 15)
    try:
        clogp = float(Crippen.MolLogP(mol))
    except Exception:
        clogp = 2.0
    lip_pen = 0.05 * max(0.0, clogp - 3.0)
    raw = 1.5 + size_term + comp + stereo + lip_pen - 0.2 * frag + hetero_term
    return float(np.clip(1.0 + (raw - 1.0), 1.0, 10.0))

# -------------- I/O helpers ----------------
def read_selfies_stream(input_path: str, is_csv: bool = False, col: str | int = "selfies", keep_header: bool = False):
    """ 流式读取数据，绝不转成大型 List 吃内存 """
    if not is_csv:
        with open(input_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    yield s
    else:
        df = pd.read_csv(input_path)
        if isinstance(col, str) and col.isdigit():
            col = int(col)
        series = df.iloc[:, col] if isinstance(col, int) else (df[col] if col in df.columns else df.iloc[:, 0])
        for x in series.astype(str).tolist():
            s = x.strip()
            if s:
                yield s

def decode_to_canonical_smiles(selfies_seq: str) -> Optional[str]:
    try:
        smi = sf.decoder(selfies_seq)
    except Exception:
        smi = selfies_seq
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    return Chem.MolToSmiles(m, canonical=True)

def extract_numeric(x, prefer: str = 'pred') -> float:
    if isinstance(x, dict):
        order = ['raw', 'used', prefer, 'pred', 'z', 'value', 'y_pred', 'score']
        for k in order:
            if k in x and isinstance(x[k], numbers.Real):
                return float(x[k])
        for v in x.values():
            if isinstance(v, numbers.Real):
                return float(v)
        return float('nan')
    try:
        return float(x)
    except Exception:
        return float('nan')


def parse_property_caps(items) -> Optional[Dict[str, float]]:
    if not items:
        return None
    caps: Dict[str, float] = {}
    for item in items:
        for part in re.split(r"[,;]", str(item)):
            part = part.strip()
            if not part:
                continue
            if "=" in part:
                key, raw_value = part.split("=", 1)
            elif ":" in part:
                key, raw_value = part.split(":", 1)
            else:
                raise ValueError(f"Invalid --property-caps item {part!r}; use target=value")
            caps[key.strip()] = float(raw_value)
    return caps or None

# -------------- Plot helpers ----------------
def render_mol_card(smiles: str, props: Dict[str, float],
                    card_w: int = 360, mol_h: int = 240, text_h: int = 80) -> Image.Image:
    m = Chem.MolFromSmiles(smiles)
    card = Image.new('RGB', (card_w, mol_h + text_h), (255, 255, 255))
    if m is None:
        return card
    
    mol_img = Draw.MolToImage(m, size=(card_w, mol_h))
    card.paste(mol_img, (0, 0))
    draw = ImageDraw.Draw(card)
    
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    
    kv = [f"{k}={v:.3g}" for k, v in props.items()]
    text = "  ".join(kv)
    max_chars = 60
    lines = []
    
    while len(text) > max_chars and len(lines) < 2:
        cut = text.rfind(' ', 0, max_chars)
        if cut <= 0:
            cut = max_chars
        lines.append(text[:cut])
        text = text[cut:].lstrip()
    lines.append(text)
    
    y0 = mol_h + 6
    for i, line in enumerate(lines[:3]):
        bbox = draw.textbbox((0, 0), line, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        draw.text(((card_w - w) // 2, y0 + i * (h + 2)), line, fill=(0, 0, 0), font=font)
        
    return card

# ❗ 这里已经彻底修复了 n_rows 的问题 ❗
def save_single_page(cards: list[Image.Image], out_dir: str, page_idx: int,
                     n_cols: int = 5, n_rows: int = 4, pad: int = 10, prefix: str = 'page') -> str:
    if not cards:
        return ""
    w, h = cards[0].size
    rows_needed = math.ceil(len(cards) / n_cols)
    canvas_w = n_cols * w + (n_cols + 1) * pad
    canvas_h = rows_needed * h + (rows_needed + 1) * pad
    canvas = Image.new('RGB', (canvas_w, canvas_h), (255, 255, 255))
    
    for i, card in enumerate(cards):
        r = i // n_cols
        c = i % n_cols
        x = pad + c * (w + pad)
        y = pad + r * (h + pad)
        canvas.paste(card, (x, y))
        
    out_path = os.path.join(out_dir, f"{prefix}_{page_idx:04d}.png")
    canvas.save(out_path)
    return out_path

# -------------- Main pipeline ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--csv', action='store_true')
    ap.add_argument('--col', default='selfies')
    ap.add_argument('--keep-header', action='store_true')

    ap.add_argument('--train', default=None)
    ap.add_argument('--train-csv', action='store_true')
    ap.add_argument('--train-col', default='smiles')
    ap.add_argument('--train-type', choices=['selfies', 'smiles'], default='smiles')

    ap.add_argument('--predictor', required=True)
    ap.add_argument('--predictor-stats', required=True)
    ap.add_argument('--targets', nargs='+', required=True)
    ap.add_argument('--goals', nargs='+', required=True)
    ap.add_argument('--weights', nargs='+', type=float, required=True)
    ap.add_argument('--target-values', nargs='*', default=None)
    ap.add_argument(
        '--property-caps',
        nargs='*',
        default=None,
        help='Raw-unit reward caps, e.g. homo=-7.71 gap=3.52 MolMR=134.3 LogP=6.52',
    )
    ap.add_argument('--zscore', action='store_true')
    ap.add_argument('--invalid-penalty', type=float, default=-2.0)
    ap.add_argument('--clean-neutral-bonus', type=float, default=0.0)
    ap.add_argument('--sa-bonus', type=float, default=0.0)
    ap.add_argument('--sa-bonus-threshold', type=float, default=5.0)

    ap.add_argument('--vgae-ckpt', default=None)
    ap.add_argument('--vgae-mean', default=None)
    ap.add_argument('--vgae-cov', default=None)
    ap.add_argument('--vgae-zbank', default=None)
    ap.add_argument('--vgae-gate-stats', default=None)
    ap.add_argument('--vgae-weight', type=float, default=0.0)
    ap.add_argument(
        '--vgae-reward-mode',
        choices=['raw', 'norm', 'hinge_norm'],
        default='raw',
        help='VGAE soft reward mode used for rescoring samples.',
    )
    ap.add_argument(
        '--vgae-reward-threshold',
        type=float,
        default=None,
        help='Optional s threshold for norm/hinge_norm VGAE reward. Defaults to gate_stats s_thr.',
    )
    ap.add_argument('--vgae-gate', default='off')
    ap.add_argument('--vgae-warmup', type=int, default=0)
    ap.add_argument('--vgae-anneal', default=None)
    ap.add_argument('--gate-metric', choices=['euclid', 'maha'], default='euclid')
    ap.add_argument('--len-target', type=int, default=0)
    ap.add_argument('--len-lambda', type=float, default=0.0)
    ap.add_argument('--len-lambda-quad', type=float, default=0.0)
    ap.add_argument('--ha-target', type=int, default=0)
    ap.add_argument('--ha-lambda', type=float, default=0.0)
    ap.add_argument('--ha-lambda-quad', type=float, default=0.0)
    ap.add_argument('--aromatic-ring-target', type=int, default=0)
    ap.add_argument('--aromatic-ring-lambda', type=float, default=0.0)
    ap.add_argument('--aromatic-frac-target', type=float, default=0.0)
    ap.add_argument('--aromatic-frac-lambda', type=float, default=0.0)
    ap.add_argument('--min-reward-tokens', type=int, default=0)
    ap.add_argument('--short-token-penalty', type=float, default=0.0)
    ap.add_argument('--min-heavy-atoms', type=int, default=0)
    ap.add_argument('--light-atom-penalty', type=float, default=0.0)

    ap.add_argument('--outdir', required=True)
    ap.add_argument('--sa-thr', type=float, default=5.0)
    ap.add_argument('--n-top-radar', type=int, default=20)
    ap.add_argument('--n-top-mols', type=int, default=1000)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    img_dir = os.path.join(args.outdir, 'mols')
    os.makedirs(img_dir, exist_ok=True)
    radar_dir = os.path.join(args.outdir, 'radars')
    os.makedirs(radar_dir, exist_ok=True)

    train_smiles = set()
    if args.train:
        print(f"[prog] Loading and internally deduplicating training set from {args.train}...")
        try:
            for x in read_selfies_stream(args.train, is_csv=args.train_csv, col=args.train_col, keep_header=args.keep_header):
                item = str(x).strip()
                if not item: continue
                
                if args.train_type == 'selfies':
                    smi = decode_to_canonical_smiles(item)
                else: 
                    m = Chem.MolFromSmiles(item)
                    smi = Chem.MolToSmiles(m, canonical=True) if m else None
                
                if smi:
                    train_smiles.add(smi)
            print(f"[info] Extracted {len(train_smiles)} UNIQUE VALID molecules from training set.")
        except Exception as e:
            print(f"[WARN] Failed to process training set: {e}")

    cfg = MultiObjConfig(
        targets=args.targets,
        goals=[g.lower() for g in args.goals],
        weights=[float(w) for w in args.weights],
        target_values=[(float(x) if x not in (None, 'None') else None) for x in (args.target_values or [])] + [None] * (len(args.targets) - len(args.target_values or [])),
        property_caps=parse_property_caps(args.property_caps),
        use_zscore=bool(args.zscore),
        invalid_penalty=float(args.invalid_penalty),
        clean_neutral_bonus=float(args.clean_neutral_bonus or 0.0),
        sa_bonus=float(args.sa_bonus or 0.0),
        sa_bonus_threshold=float(args.sa_bonus_threshold or 5.0),
        predictor_path=args.predictor,
        predictor_stats_path=args.predictor_stats,
        vgae_ckpt=(args.vgae_ckpt or None),
        vgae_mean_path=(args.vgae_mean or None),
        vgae_cov_path=(args.vgae_cov or None),
        vgae_zbank_path=(args.vgae_zbank or None),
        vgae_gate_stats_path=(args.vgae_gate_stats or None),
        vgae_weight=float(args.vgae_weight or 0.0),
        vgae_reward_mode=str(args.vgae_reward_mode or 'raw'),
        vgae_reward_threshold=args.vgae_reward_threshold,
        vgae_gate=(args.vgae_gate or 'off'),
        vgae_warmup=int(args.vgae_warmup or 0),
        vgae_anneal=(args.vgae_anneal or None),
        gate_metric=str(args.gate_metric),
        len_target=(args.len_target or None),
        len_lambda=float(args.len_lambda or 0.0),
        len_lambda_quad=float(args.len_lambda_quad or 0.0),
        ha_target=(args.ha_target or None),
        ha_lambda=float(args.ha_lambda or 0.0),
        ha_lambda_quad=float(args.ha_lambda_quad or 0.0),
        aromatic_ring_target=(int(args.aromatic_ring_target) if int(args.aromatic_ring_target or 0) > 0 else None),
        aromatic_ring_lambda=float(args.aromatic_ring_lambda or 0.0),
        aromatic_frac_target=(float(args.aromatic_frac_target) if float(args.aromatic_frac_target or 0.0) > 0.0 else None),
        aromatic_frac_lambda=float(args.aromatic_frac_lambda or 0.0),
        min_reward_tokens=(int(args.min_reward_tokens) if int(args.min_reward_tokens or 0) > 0 else None),
        short_token_penalty=float(args.short_token_penalty or 0.0),
        min_heavy_atoms=(int(args.min_heavy_atoms) if int(args.min_heavy_atoms or 0) > 0 else None),
        light_atom_penalty=float(args.light_atom_penalty or 0.0),
    )
    
    R = MultiObjectiveReward(model_path=args.predictor, stats_path=args.predictor_stats,
                             cfg=cfg, gen_mode='selfies', featurizer='auto')

    rows = []
    seen_smiles = set(train_smiles)
    dup_train_count = 0
    dup_gen_count = 0
    invalid_count = 0
    kept = 0

    print("[prog] Phase 1: Evaluating sequences (STREAMING MODE, OOM SAFE)...")
    tmp_base = tempfile.gettempdir()

    for idx, s in enumerate(read_selfies_stream(args.input, is_csv=args.csv, col=args.col, keep_header=args.keep_header)):
        core = s.strip().replace(' ', '')
        if not core: continue

        seq = f"<{core}>"
        total, info = R.score_one(seq)

        final_smi = info.get('smiles') if info.get('valid', False) else None
        if not final_smi:
            invalid_count += 1
            continue
        
        mol = Chem.MolFromSmiles(final_smi)
        if not mol:
            invalid_count += 1
            continue

        smi_canonical = Chem.MolToSmiles(mol, canonical=True)
        if smi_canonical in train_smiles:
            dup_train_count += 1
            continue
        if smi_canonical in seen_smiles:
            dup_gen_count += 1
            continue
            
        seen_smiles.add(smi_canonical)
        
        sa = synthetic_accessibility_score(mol)
        vgae_raw = info.get('vgae_score', np.nan)
        vgae_score = float(vgae_raw) if isinstance(vgae_raw, numbers.Real) else np.nan

        parts = info.get('parts', {}) if isinstance(info.get('parts'), dict) else {}
        per_target = {}
        for t in args.targets:
            v = parts.get(t, np.nan)
            per_target[t] = extract_numeric(v, prefer='z' if cfg.use_zscore else 'pred')

        rows.append({
            'index': idx,
            'selfies': core,
            'smiles': final_smi,
            'SA': float(sa),
            **{f"pred_{t}": float(per_target[t]) for t in args.targets},
            'vgae_score': vgae_score,
            'reward': float(total),
        })
        kept += 1
        
        if kept % 50 == 0:
            print(f"  ... successfully evaluated {kept} NOVEL & VALID molecules")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            for p in glob.glob(os.path.join(tmp_base, 'chemprop_tmp_*')):
                try: shutil.rmtree(p)
                except Exception: pass

        # ❗超级加速补丁：只要攒够 5000 个分子（足够筛选前1000名了），立刻结束打分去画图！❗
        if kept >= 500000:
            print(f"\n[🚀 加速机制触发] 已经收集满 {kept} 个全新的优质分子，停止评估以节省时间！")
            break

    print("==========================================================")
    print(f"[STAT] Invalid Decoding:         {invalid_count}")
    print(f"[STAT] Duplicates of Train Set:  {dup_train_count}")
    print(f"[STAT] Duplicates inside Gen:    {dup_gen_count}")
    print(f"[STAT] Final NOVEL & VALID:      {kept}")
    print("==========================================================")

    if not rows:
        print('[ERR] No novel valid molecules left to process. Exiting.')
        return

    df = pd.DataFrame(rows)
    df = df.sort_values('reward', ascending=False).reset_index(drop=True)
    
    top_n = min(args.n_top_mols, len(df))
    df_top = df.head(top_n).copy()
    print(f"[prog] Phase 2: Generating batched grid images for the Top {top_n} molecules...")

    cards = []
    page_paths = []
    page_idx = 1
    per_page = 20
    img_pages_col = []
    img_tiles_col = []

    for i, row in df_top.iterrows():
        smi = row['smiles']
        show_props = {**{t: row[f"pred_{t}"] for t in args.targets}, 'SA': row['SA'], 'Reward': row['reward']}
        
        card = render_mol_card(smi, show_props, card_w=360, mol_h=240, text_h=80)
        cards.append(card)
        
        current_page_name = os.path.join('mols', f"page_{page_idx:04d}.png")
        img_pages_col.append(current_page_name)
        img_tiles_col.append(len(cards) - 1)

        if len(cards) == per_page:
            path = save_single_page(cards, img_dir, page_idx, n_cols=5, n_rows=4, pad=10, prefix='page')
            page_paths.append(path)
            for c in cards:
                c.close() 
            cards.clear()
            page_idx += 1

    if cards:
        path = save_single_page(cards, img_dir, page_idx, n_cols=5, n_rows=4, pad=10, prefix='page')
        page_paths.append(path)
        for c in cards:
            c.close()
        cards.clear()

    full_img_pages = img_pages_col + [""] * (len(df) - top_n)
    full_img_tiles = img_tiles_col + [-1] * (len(df) - top_n)
    df['img_page'] = full_img_pages
    df['img_tile'] = full_img_tiles

    df_all_csv = os.path.join(args.outdir, 'all_molecules.csv')
    df.to_csv(df_all_csv, index=False)
    print(f'[OK] Evaluated {len(df)} novel molecules. Full data saved to: {df_all_csv}')
    print(f'[OK] Saved {len(page_paths)} pages of top molecule grids to {img_dir}')

    print("[prog] Phase 4: Generating radar charts for high-reward, low-SA novel molecules...")
    df_ok = df[df['SA'] < float(args.sa_thr)].copy()
    if df_ok.empty:
        print(f"[WARN] No novel molecules with SA < {args.sa_thr}.")
        return
    
    df_ok = df_ok.sort_values('reward', ascending=False).reset_index(drop=True)
    df_ok_csv = os.path.join(args.outdir, f'sa_lt_{int(args.sa_thr)}.csv')
    df_ok.to_csv(df_ok_csv, index=False)
    print(f'[OK] Wrote SA filtered data to: {df_ok_csv}')

    topN_radar = int(min(args.n_top_radar, len(df_ok)))
    tops_radar = df_ok.head(topN_radar)

    finite_rows = []
    for _, row in tops_radar.iterrows():
        prop_vals = []
        ok = True
        for t in args.targets:
            try:
                v = float(row.get(f'pred_{t}', np.nan))
            except Exception:
                v = np.nan
            if not np.isfinite(v):
                ok = False
                break
            prop_vals.append(v)
        if ok:
            finite_rows.append(prop_vals)

    if cfg.use_zscore or not finite_rows:
        vmin, vmax = None, None
    else:
        finite_arr = np.asarray(finite_rows, dtype=float)
        vmin = float(np.min(finite_arr))
        vmax = float(np.max(finite_arr))

    for i, row in tops_radar.iterrows():
        smi = row['smiles']
        m = Chem.MolFromSmiles(smi)
        if m is None: continue
            
        mol_img = Draw.MolToImage(m, size=(300, 225))
        props = {t: float(row.get(f'pred_{t}', np.nan)) for t in args.targets}
        title = f"Top{i+1}: Reward={row['reward']:.3f}, SA={row['SA']:.2f}"
        out_png = os.path.join(radar_dir, f"radar_top_{i+1:02d}.png")
        
        labels = list(props.keys())
        data = [float(props[k]) for k in labels]
        if not all(np.isfinite(v) for v in data):
            continue
        N = len(labels)
        angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
        data += data[:1]; angles += angles[:1]
        
        fig = plt.figure(figsize=(4, 4))
        ax = plt.subplot(111, polar=True)
        ax.plot(angles, data, linewidth=1)
        ax.fill(angles, data, alpha=0.15)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=8)
        
        if vmin is not None and vmax is not None and np.isfinite(vmin) and np.isfinite(vmax) and vmax > vmin:
            ax.set_ylim(vmin, vmax)
        else:
            lo, hi = min(data), max(data)
            pad = 0.05 * (hi - lo + 1e-6)
            lo_eff, hi_eff = lo - pad, hi + pad
            if not (np.isfinite(lo_eff) and np.isfinite(hi_eff)):
                plt.close(fig)
                continue
            ax.set_ylim(lo_eff, hi_eff)
            
        ax.set_title(title, fontsize=10, pad=12)
        try:
            imagebox = OffsetImage(mol_img, zoom=0.35)
            ab = AnnotationBbox(imagebox, (0, 0), frameon=False)
            ax.add_artist(ab)
        except Exception: pass
        fig.savefig(out_png, bbox_inches='tight', dpi=200)
        plt.close(fig)

    print(f"[OK] Saved {topN_radar} radar charts to {radar_dir}")

if __name__ == '__main__':
    main()
