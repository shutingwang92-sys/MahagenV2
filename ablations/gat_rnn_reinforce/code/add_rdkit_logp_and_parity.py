#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CSV RDKit descriptor parity plot (publication-ready style).

usage example
python add_rdkit_logp_styled.py \
  --csv  ./data/test_full.csv \
  --out  ./data/test_full_with_logp.csv \
  --plot ./plots/logp_parity.png \
  --smiles-col smiles \
  --phys-col "pred_LogP" \
  --descriptor LogP \
  --quiet-rdkit
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen

# ==========================================
# 1. plot
# ==========================================
# path
FONT_CANDIDATES = [
    os.environ.get("TR_MOLGEN_FONT", ""),
    "./arial.ttf",
    "arial.ttf"
]

def setup_style():
    """matplotlib"""
    # 1. Arial
    font_loaded = False
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            try:
                fm.fontManager.addfont(path)
                prop = fm.FontProperties(fname=path)
                plt.rcParams['font.family'] = 'sans-serif'
                plt.rcParams['font.sans-serif'] = [prop.get_name(), 'Arial', 'DejaVu Sans']
                print(f"[Plot] Loaded font from: {path}")
                font_loaded = True
                break
            except Exception as e:
                print(f"[Plot] Warning: Failed to load font {path}: {e}")
    
    if not font_loaded:
        print("[Plot] Warning: Arial font not found. Using default sans-serif.")
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']

    # 2. parameter (3.5 inch, 7pt/8pt)
    plt.rcParams['mathtext.fontset'] = 'stixsans' # translated comment
    plt.rcParams['axes.unicode_minus'] = False 
    plt.rcParams['font.size'] = 7           
    plt.rcParams['axes.labelsize'] = 8      
    plt.rcParams['axes.titlesize'] = 8      
    plt.rcParams['xtick.labelsize'] = 7     
    plt.rcParams['ytick.labelsize'] = 7     
    plt.rcParams['legend.fontsize'] = 7     

# ==========================================
# 2. RDKit descriptors
# ==========================================
def compute_rdkit_descriptor(smiles: str, descriptor: str) -> float:
    """Return an RDKit Crippen descriptor; NaN if invalid."""
    if not isinstance(smiles, str) or not smiles.strip():
        return float("nan")
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return float("nan")
        key = descriptor.lower()
        if key == "logp":
            return float(Crippen.MolLogP(m))
        if key == "molmr":
            return float(Crippen.MolMR(m))
        raise ValueError(f"Unsupported RDKit descriptor: {descriptor}")
    except Exception:
        return float("nan")

def insert_column_after(df: pd.DataFrame, after_col: str, new_col: str, values) -> pd.DataFrame:
    """Insert new_col right after after_col."""
    if new_col in df.columns:
        df = df.drop(columns=[new_col])
    
    if after_col in df.columns:
        idx = df.columns.get_loc(after_col) + 1
        df.insert(idx, new_col, values)
    else:
        df[new_col] = values
    return df

# ==========================================
# 3. plot (Seaborn JointGrid)
# ==========================================
def plot_parity_styled(x, y, xlabel, ylabel, out_path):
    """
    marginal distribution statistics box advanced
    x: RDKit values
    y: Phys values
    """
    # translated comment
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    
    if len(x) == 0:
        print("[Plot] Error: No valid data points to plot.")
        return

    # translated comment
    n_count = len(x)
    mae = mean_absolute_error(x, y)
    rmse = np.sqrt(mean_squared_error(x, y))
    r2 = r2_score(x, y)

    # translated comment
    vmin, vmax = min(x.min(), y.min()), max(x.max(), y.max())
    span = vmax - vmin
    lo, hi = vmin - span * 0.05, vmax + span * 0.05

    # --- plot ---
    # translated comment
    g = sns.JointGrid(x=x, y=y, height=3.5, ratio=5)

    # translated comment
    g.plot_joint(plt.scatter, color='#4c72b0', s=15, alpha=0.7, 
                 edgecolor='white', linewidth=0.4)

    # translated comment
    g.plot_marginals(sns.kdeplot, fill=True, color='#4c72b0', alpha=0.3, linewidth=0)

    # translated comment
    g.ax_joint.plot([lo, hi], [lo, hi], linestyle='--', color='gray', linewidth=1.0, alpha=0.8)

    # translated comment
    g.ax_joint.set_xlabel(xlabel)
    g.ax_joint.set_ylabel(ylabel)
    g.ax_joint.set_xlim(lo, hi)
    g.ax_joint.set_ylim(lo, hi)

    # 5. (contains N, MAE, RMSE, R2)
    stats_text = (f"N = {n_count}\n"
                  f"MAE: {mae:.3f}\n"
                  f"RMSE: {rmse:.3f}\n"
                  f"R$^2$: {r2:.3f}")
    
    props = dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='black', linewidth=0.5, alpha=1.0)
    
    # translated comment
    g.ax_joint.text(0.95, 0.05, stats_text, transform=g.ax_joint.transAxes,
                    ha='right', va='bottom', bbox=props, fontsize=7)

    # translated comment
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    
    # PNG (300 DPI)
    g.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"[Plot] Saved PNG: {out_path}")
    
    # PDF
    pdf_path = os.path.splitext(out_path)[0] + ".pdf"
    g.savefig(pdf_path, bbox_inches='tight')
    print(f"[Plot] Saved PDF: {pdf_path}")
    
    plt.close()

# ==========================================
# translated comment
# ==========================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="输入CSV（包含 smiles 与 物理值）")
    ap.add_argument("--out", required=True, help="输出CSV（会新增 rdkit 计算列）")
    ap.add_argument("--plot", required=True, help="输出图路径 (PNG)")

    ap.add_argument("--smiles-col", default="smiles", help="SMILES 列名")
    ap.add_argument("--phys-col", default="pred_LogP", help="物理尺度值列名 (y轴)")
    ap.add_argument("--rdkit-col", default="rdkit_LogP", help="RDKit 计算值列名 (x轴)")
    ap.add_argument("--descriptor", choices=["LogP", "MolMR"], default="LogP", help="RDKit descriptor to compute")

    ap.add_argument("--quiet-rdkit", action="store_true", help="静默RDKit错误日志")
    args = ap.parse_args()

    # Keep old calls backward compatible, while making MolMR calls concise.
    if args.descriptor == "MolMR":
        if args.phys_col == "pred_LogP":
            args.phys_col = "pred_MolMR"
        if args.rdkit_col == "rdkit_LogP":
            args.rdkit_col = "rdkit_MolMR"

    # plot
    setup_style()

    if args.quiet_rdkit:
        RDLogger.DisableLog("rdApp.error")
        RDLogger.DisableLog("rdApp.warning")

    # translated comment
    if not os.path.exists(args.csv):
        raise FileNotFoundError(f"输入文件不存在: {args.csv}")
        
    df = pd.read_csv(args.csv)

    if args.smiles_col not in df.columns:
        raise KeyError(f"CSV中找不到SMILES列: '{args.smiles_col}'")
    
    has_phys = args.phys_col in df.columns
    if not has_phys:
        print(f"Warning: 物理列 '{args.phys_col}' 不存在，将只计算 RDKit 值，不画图。")

    print(f"正在计算 RDKit {args.descriptor} (Total: {len(df)})...")
    rdkit_vals = [compute_rdkit_descriptor(str(s), args.descriptor) for s in df[args.smiles_col]]
    
    # translated comment
    # SMILES
    insert_pos = args.phys_col if has_phys else args.smiles_col
    df = insert_column_after(df, insert_pos, args.rdkit_col, rdkit_vals)

    # CSV
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"[OK] Wrote CSV: {args.out}")

    # translated comment
    if has_phys:
        x_vals = pd.to_numeric(df[args.rdkit_col], errors="coerce").values
        y_vals = pd.to_numeric(df[args.phys_col], errors="coerce").values
        
        xlabel = f"RDKit {args.descriptor}"
        ylabel = args.phys_col
        
        plot_parity_styled(x_vals, y_vals, xlabel, ylabel, args.plot)

if __name__ == "__main__":
    main()
