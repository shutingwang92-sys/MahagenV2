#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if "reward" not in df.columns:
        if "common_score_rl12_formula" in df.columns:
            df["reward"] = pd.to_numeric(df["common_score_rl12_formula"], errors="coerce")
        elif "common_score_pred_formula" in df.columns:
            df["reward"] = pd.to_numeric(df["common_score_pred_formula"], errors="coerce")
        else:
            df["reward"] = pd.NA

    if "SA" not in df.columns:
        if " output_sas" in df.columns:
            df["SA"] = pd.to_numeric(df[" output_sas"], errors="coerce")
        elif "output_sas" in df.columns:
            df["SA"] = pd.to_numeric(df["output_sas"], errors="coerce")
        else:
            df["SA"] = pd.NA

    if "index" not in df.columns:
        df.insert(0, "index", range(len(df)))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
