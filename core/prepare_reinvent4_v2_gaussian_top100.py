#!/usr/bin/env python3
from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem


RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parent
RUN_NAME = os.environ.get("RUN_NAME", "reinvent4-V2")
INPUT_CSV = Path(
    os.environ.get(
        "INPUT_CSV",
        PROJECT_ROOT / "reinvent4_opv/outputs/reinvent4-V2/all_molecules_physical_with_rdkit.csv",
    )
)
TRAIN_CSV = Path(os.environ.get("TRAIN_CSV", PROJECT_ROOT / "data/opv.csv"))
CALC_DIR = Path(
    os.environ.get(
        "CALC_DIR",
        PROJECT_ROOT / "reinvent4_v2_clean_top100_gaussian_20260529",
    )
)
TOPK = int(os.environ.get("TOPK", "100"))
ALLOW_EXPLICIT_CHIRAL_C_H = os.environ.get("ALLOW_EXPLICIT_CHIRAL_C_H", "1").strip() == "1"

ROUTE_OPT = "#p opt PBEPBE/def2SVP EmpiricalDispersion=GD3BJ SCF=(XQC,MaxCycle=256)"
ROUTE_SP = "#p PBE1PBE/def2SVP geom=check guess=read SCF=(XQC,MaxCycle=256)"
GAUSSIAN_MEM = "32GB"
GAUSSIAN_NPROC = "16"
SLURM_MEM = "40G"
SLURM_PARTITION = "cu"
SLURM_ACCOUNT = "users"
SLURM_CONCURRENCY = "5"
JOB_NAME = "reinvent4v2_top100_g16"
BRACKET_RE = re.compile(r"\[([^\]]+)\]")


def mol_from_smiles(smiles: object):
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    return Chem.MolFromSmiles(smiles.strip())


def canonical_smiles(smiles: object) -> str | None:
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def load_train_set() -> set[str]:
    train = pd.read_csv(TRAIN_CSV, low_memory=False)
    if "smiles" not in train.columns:
        raise KeyError(f"missing smiles column: {TRAIN_CSV}")
    return set(train["smiles"].map(canonical_smiles).dropna().unique())


def has_disallowed_explicit_heavy_h(smiles: object) -> bool:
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


def clean_reason(smiles: object, mol) -> str:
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


def select_clean_topk() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    if "smiles" not in df.columns:
        raise KeyError(f"missing smiles column: {INPUT_CSV}")

    score_col = "reward" if "reward" in df.columns else "common_score_rl12_formula"
    if score_col not in df.columns:
        raise KeyError(f"missing reward/common_score column: {INPUT_CSV}")

    df[score_col] = pd.to_numeric(df[score_col], errors="coerce")
    df = df.sort_values(score_col, ascending=False, na_position="last").reset_index(drop=True)
    df["selection_score"] = df[score_col]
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
        ("input_csv", str(INPUT_CSV)),
        ("train_csv", str(TRAIN_CSV)),
        ("score_column", score_col),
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


def write_gjf(mol, filename: Path, rank: int) -> None:
    mol = Chem.AddHs(mol)
    used_2d_fallback = False
    params = AllChem.ETKDGv3()
    params.randomSeed = 42 + rank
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
    with filename.open("w") as f:
        f.write("%chk=gaussian.chk\n")
        f.write(f"%nprocshared={GAUSSIAN_NPROC}\n")
        f.write(f"%mem={GAUSSIAN_MEM}\n")
        f.write(f"{ROUTE_OPT}\n\n")
        f.write(f"Step 1: Geometry Optimization (PBE+D3BJ) for clean {RUN_NAME} top100\n\n")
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
        f.write(f"Step 2: Single Point Energy (PBE0) for clean {RUN_NAME} top100\n\n")
        f.write("0 1\n\n")


def write_submit_script() -> None:
    script = f"""#!/bin/bash
# Submit from this directory:
#   sbatch submit_clean100_array.sh

#SBATCH --job-name={JOB_NAME}
#SBATCH --account={SLURM_ACCOUNT}
#SBATCH --partition={SLURM_PARTITION}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={GAUSSIAN_NPROC}
#SBATCH --mem={SLURM_MEM}
#SBATCH --array=1-{TOPK}%{SLURM_CONCURRENCY}
#SBATCH --error=logs/%A_%a.err
#SBATCH --output=logs/%A_%a.out

set -eo pipefail
set +u

SCRIPT_DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p logs scratch

TASK_ID_RAW="${{SLURM_ARRAY_TASK_ID:-${{1:-}}}}"
if [ -z "$TASK_ID_RAW" ]; then
    echo "No task id found. Use sbatch array or run: bash submit_clean100_array.sh <1-{TOPK}>" >&2
    exit 2
fi

TASK_ID="$(printf "%03d" "$TASK_ID_RAW")"
TASK_DIR="${{TASKS_DIR:-$SCRIPT_DIR/tasks}}/task_${{TASK_ID}}"

if [ ! -d "$TASK_DIR" ]; then
    echo "Task directory does not exist: $TASK_DIR" >&2
    exit 2
fi

export GAUSS_SCRDIR="${{GAUSS_SCRDIR:-$SCRIPT_DIR/scratch/${{SLURM_ARRAY_JOB_ID:-${{SLURM_JOB_ID:-manual}}}}_${{TASK_ID}}}}"
mkdir -p "$GAUSS_SCRDIR"

if [ -n "${{GAUSSIAN_MODULE:-}}" ] && command -v module >/dev/null 2>&1; then
    module load "$GAUSSIAN_MODULE"
fi

if ! command -v g16 >/dev/null 2>&1; then
    export g16root="${{G16ROOT:-/public/software}}"
    export GAUSS_EXEDIR="${{GAUSS_EXEDIR:-$g16root/g16}}"
    export LD_LIBRARY_PATH="${{LD_LIBRARY_PATH:-}}:$GAUSS_EXEDIR"
    export PATH="$GAUSS_EXEDIR:$PATH"
    if [ -r "$GAUSS_EXEDIR/bsd/g16.profile" ]; then
        set +e
        source "$GAUSS_EXEDIR/bsd/g16.profile"
        profile_status=$?
        set -e
        if [ "$profile_status" -ne 0 ]; then
            echo "Warning: g16.profile returned $profile_status; continuing" >&2
        fi
    fi
fi

if ! command -v g16 >/dev/null 2>&1; then
    echo "g16 executable not found. Set GAUSSIAN_MODULE, G16ROOT, GAUSS_EXEDIR, or PATH." >&2
    exit 127
fi

cd "$TASK_DIR"

FILENAME=gaussian.gjf
if [ ! -f "$FILENAME" ]; then
    echo "$FILENAME does not exist in $TASK_DIR" >&2
    exit 1
fi

echo "[$(date '+%F %T')] Starting Gaussian task $TASK_ID on host $(hostname), cwd=$PWD"
set +e
g16 "$FILENAME"
g16_status=$?
set -e
echo "[$(date '+%F %T')] Gaussian task $TASK_ID finished with exit status $g16_status"

if [ "$g16_status" -eq 0 ]; then
    rmdir "$GAUSS_SCRDIR" 2>/dev/null || true
fi

exit "$g16_status"
"""
    path = CALC_DIR / "submit_clean100_array.sh"
    path.write_text(script)
    path.chmod(0o755)


def write_readme() -> None:
    readme = f"""# {RUN_NAME} clean top100 Gaussian package

This directory contains the clean top {TOPK} {RUN_NAME} molecules selected for Gaussian validation.

Selection source: `{INPUT_CSV}`

Selection rule: sort by `reward`/common score, canonicalize and deduplicate, remove training-set overlaps, then keep neutral, single-fragment, non-radical molecules with no charged atoms.

Default calculation protocol in each `.gjf`:

- Geometry optimization: `PBEPBE/def2SVP EmpiricalDispersion=GD3BJ`
- Single point: `PBE1PBE/def2SVP`
- Charge/multiplicity: `0 1`
- Gaussian resources in the input: `%nprocshared={GAUSSIAN_NPROC}`, `%mem={GAUSSIAN_MEM}`

Submit on Slurm:

```bash
cd {CALC_DIR.name}
sbatch submit_clean100_array.sh
```

The default array is `1-{TOPK}%{SLURM_CONCURRENCY}`.
"""
    (CALC_DIR / "README_transfer.md").write_text(readme)


def write_manifests() -> None:
    gjfs = sorted(CALC_DIR.glob("tasks/task_*/gaussian.gjf"))
    (CALC_DIR / "gaussian_input_files.txt").write_text("\n".join(str(p.relative_to(CALC_DIR)) for p in gjfs) + "\n")
    files = [
        "README_transfer.md",
        "gaussian_input_files.txt",
        "manifest_files.txt",
        "screening_summary.csv",
        "selected_clean_top100.csv",
        "submit_clean100_array.sh",
    ]
    files.extend(str(p.relative_to(CALC_DIR)) for p in gjfs)
    (CALC_DIR / "manifest_files.txt").write_text("\n".join(files) + "\n")


def prepare_tasks(selected: pd.DataFrame) -> None:
    tasks_dir = CALC_DIR / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    for _, row in selected.iterrows():
        clean_rank = int(row["clean_rank"])
        task_dir = tasks_dir / f"task_{clean_rank:03d}"
        task_dir.mkdir(parents=True, exist_ok=True)
        mol = mol_from_smiles(row["smiles"])
        write_gjf(mol, task_dir / "gaussian.gjf", clean_rank)


def main() -> None:
    selected, summary = select_clean_topk()
    CALC_DIR.mkdir(parents=True, exist_ok=True)
    selected.to_csv(CALC_DIR / "selected_clean_top100.csv", index=False)
    summary.to_csv(CALC_DIR / "screening_summary.csv", index=False)
    prepare_tasks(selected)
    write_submit_script()
    write_readme()
    write_manifests()

    print(f"run_name={RUN_NAME}")
    print(f"input_csv={INPUT_CSV}")
    print(f"train_csv={TRAIN_CSV}")
    print(f"calc_dir={CALC_DIR}")
    print(f"selected={len(selected)}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
