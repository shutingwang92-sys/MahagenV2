#!/usr/bin/env python3
import os
import re
import shutil
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")


PROJECT_ROOT = Path(os.environ.get("CORE_ROOT", Path(__file__).resolve().parent))
INPUT_CSV = Path(os.environ.get("INPUT_CSV", PROJECT_ROOT / "ckpts/rl_12/outputs/all_molecules_dedup.csv"))
TRAIN_CSV = Path(os.environ.get("TRAIN_CSV", PROJECT_ROOT / "data/opv.csv"))
SUBMIT_SCRIPT = Path(os.environ.get("SUBMIT_SCRIPT", PROJECT_ROOT / "gaussian_sub.sh"))
CALC_DIR = Path(
    os.environ.get(
        "CALC_DIR",
        PROJECT_ROOT / "DFT/rl12_gaussian_top100_clean_neutral_singlet",
    )
)
TOPK = int(os.environ.get("TOPK", "100"))
SUBMIT_JOBS = os.environ.get("SUBMIT_JOBS", "0").strip() == "1"
ALLOW_EXPLICIT_CHIRAL_C_H = os.environ.get("ALLOW_EXPLICIT_CHIRAL_C_H", "1").strip() == "1"
JOB_LABEL = os.environ.get("JOB_LABEL", "RL12")

ROUTE_OPT = os.environ.get(
    "ROUTE_OPT",
    "#p opt PBEPBE/def2TZVP EmpiricalDispersion=GD3 SCF=(XQC,MaxCycle=512)",
)
ROUTE_SP = os.environ.get(
    "ROUTE_SP",
    "#p PBE1PBE/def2TZVP geom=check guess=read SCF=(XQC,MaxCycle=512)",
)
GAUSSIAN_MEM = os.environ.get("GAUSSIAN_MEM", "32GB")
GAUSSIAN_NPROC = os.environ.get("GAUSSIAN_NPROC", "32")
BRACKET_RE = re.compile(r"\[([^\]]+)\]")


def mol_from_smiles(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    return Chem.MolFromSmiles(smiles.strip())


def canonical_smiles(smiles):
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def load_train_set():
    train = pd.read_csv(TRAIN_CSV, low_memory=False)
    if "smiles" not in train.columns:
        raise KeyError(f"missing smiles column: {TRAIN_CSV}")
    return set(train["smiles"].map(canonical_smiles).dropna().unique())


def has_disallowed_explicit_heavy_h(smiles):
    """Reject tokens like [SH] and [PH], while allowing stereochemical [C@H]."""
    if not isinstance(smiles, str):
        return False
    for token in BRACKET_RE.findall(smiles):
        if "H" not in token:
            continue
        if ALLOW_EXPLICIT_CHIRAL_C_H and re.fullmatch(r"C@@?H[0-9]?", token):
            continue
        if token == "nH":
            continue
        return True
    return False


def clean_reason(smiles, mol):
    if mol is None:
        return "invalid_smiles"
    if len(Chem.GetMolFrags(mol)) != 1:
        return "multiple_fragments"
    if Chem.GetFormalCharge(mol) != 0:
        return "nonzero_total_charge"
    if any(atom.GetFormalCharge() != 0 for atom in mol.GetAtoms()):
        return "charged_atom"
    radical_electrons = sum(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms())
    if radical_electrons != 0:
        return "radical"
    if has_disallowed_explicit_heavy_h(smiles):
        return "disallowed_explicit_heavy_h"
    return "ok"


def select_clean_top100():
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    if "smiles" not in df.columns:
        raise KeyError(f"missing smiles column: {INPUT_CSV}")
    if "reward" not in df.columns:
        raise KeyError(f"missing reward column: {INPUT_CSV}")

    df["reward"] = pd.to_numeric(df["reward"], errors="coerce")
    df = df.sort_values("reward", ascending=False, na_position="last").reset_index(drop=True)
    df["original_reward_rank_raw"] = range(1, len(df) + 1)

    df["canonical_smiles"] = df["smiles"].map(canonical_smiles)
    invalid = int(df["canonical_smiles"].isna().sum())
    df = df[df["canonical_smiles"].notna()].copy()

    before_self_dedup = len(df)
    df = df.drop_duplicates("canonical_smiles", keep="first").reset_index(drop=True)
    df["original_reward_rank"] = range(1, len(df) + 1)

    train_set = load_train_set()
    df["is_in_train"] = df["canonical_smiles"].isin(train_set)
    df["clean_reason"] = df["smiles"].map(lambda s: clean_reason(s, mol_from_smiles(s)))

    df_clean = df[(~df["is_in_train"]) & (df["clean_reason"] == "ok")].copy().reset_index(drop=True)
    df_clean["clean_rank"] = range(1, len(df_clean) + 1)
    selected = df_clean.head(TOPK).copy()

    summary_rows = [
        ("input_rows", len(pd.read_csv(INPUT_CSV, usecols=["smiles"], low_memory=False))),
        ("invalid_smiles", invalid),
        ("self_duplicates_removed_after_reward_sort", before_self_dedup - len(df)),
        ("novel_clean_available", len(df_clean)),
        ("selected_topk", len(selected)),
        ("overlap_with_train_after_dedup", int(df["is_in_train"].sum())),
    ]
    reason_counts = df.loc[~df["is_in_train"], "clean_reason"].value_counts(dropna=False)
    for reason, count in reason_counts.items():
        summary_rows.append((f"novel_reason_{reason}", int(count)))

    return selected, pd.DataFrame(summary_rows, columns=["metric", "value"])


def write_gjf(mol, filename):
    mol = Chem.AddHs(mol)
    used_2d_fallback = False
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    res = AllChem.EmbedMolecule(mol, params)
    if res != 0:
        res = AllChem.EmbedMolecule(mol, useRandomCoords=True)
    if res != 0:
        AllChem.Compute2DCoords(mol)
        used_2d_fallback = True

    if not used_2d_fallback:
        try:
            AllChem.UFFOptimizeMolecule(mol, maxIters=500)
        except Exception:
            pass

    conf = mol.GetConformer()
    with open(filename, "w") as f:
        f.write("%chk=gaussian.chk\n")
        f.write(f"%nprocshared={GAUSSIAN_NPROC}\n")
        f.write(f"%mem={GAUSSIAN_MEM}\n")
        f.write(f"{ROUTE_OPT}\n\n")
        f.write(f"Step 1: Geometry Optimization for clean {JOB_LABEL} top100\n\n")
        f.write("0 1\n")
        for i, atom in enumerate(mol.GetAtoms()):
            pos = conf.GetAtomPosition(i)
            z = 0.0 if used_2d_fallback else pos.z
            f.write(f"{atom.GetSymbol():<2} {pos.x:>10.6f} {pos.y:>10.6f} {z:>10.6f}\n")
        f.write("\n--Link1--\n")
        f.write("%chk=gaussian.chk\n")
        f.write(f"%nprocshared={GAUSSIAN_NPROC}\n")
        f.write(f"%mem={GAUSSIAN_MEM}\n")
        f.write(f"{ROUTE_SP}\n\n")
        f.write(f"Step 2: Single Point Energy (PBE0) for clean {JOB_LABEL} top100\n\n")
        f.write("0 1\n\n")


def prepare_tasks(selected):
    CALC_DIR.mkdir(parents=True, exist_ok=True)
    if not SUBMIT_SCRIPT.exists():
        raise FileNotFoundError(f"submit script not found: {SUBMIT_SCRIPT}")

    submitted = []
    for _, row in selected.iterrows():
        clean_rank = int(row["clean_rank"])
        task_dir = CALC_DIR / f"task_{clean_rank:03d}"
        task_dir.mkdir(parents=True, exist_ok=True)

        mol = mol_from_smiles(row["smiles"])
        write_gjf(mol, task_dir / "gaussian.gjf")
        shutil.copy2(SUBMIT_SCRIPT, task_dir / "gaussian_sub.sh")

        if SUBMIT_JOBS:
            import subprocess

            result = subprocess.run(
                ["sbatch", "gaussian_sub.sh"],
                cwd=task_dir,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            submitted.append((clean_rank, result.returncode, result.stdout.strip(), result.stderr.strip()))

    return submitted


def main():
    selected, summary = select_clean_top100()
    CALC_DIR.mkdir(parents=True, exist_ok=True)
    selected_csv = CALC_DIR / "selected_clean_top100.csv"
    summary_csv = CALC_DIR / "screening_summary.csv"
    selected.to_csv(selected_csv, index=False)
    summary.to_csv(summary_csv, index=False)
    submitted = prepare_tasks(selected)

    print(f"input_csv={INPUT_CSV}")
    print(f"train_csv={TRAIN_CSV}")
    print(f"calc_dir={CALC_DIR}")
    print(f"selected_csv={selected_csv}")
    print(f"summary_csv={summary_csv}")
    print(f"selected={len(selected)}")
    print(f"submit_jobs={SUBMIT_JOBS}")
    if submitted:
        for clean_rank, returncode, stdout, stderr in submitted:
            print(f"submit task_{clean_rank:03d}: rc={returncode} stdout={stdout} stderr={stderr}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
