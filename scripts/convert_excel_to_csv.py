#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Excel dataset to CSV for Azure ML Tabular asset.")
    parser.add_argument("--input_xlsx", type=str, required=True, help="Path to the input .xlsx file")
    parser.add_argument("--output_csv", type=str, required=True, help="Path to the output .csv file")
    parser.add_argument("--sheet", type=str, default=None, help="Optional sheet name (defaults to first sheet)")
    args = parser.parse_args()

    in_path = Path(args.input_xlsx)
    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        raise FileNotFoundError(f"Input Excel file not found: {in_path}")

    # Read Excel (requires openpyxl installed)
    if args.sheet is None:
        # Read the first sheet if no sheet name specified
        df = pd.read_excel(in_path, sheet_name=0, engine="openpyxl")
    else:
        df = pd.read_excel(in_path, sheet_name=args.sheet, engine="openpyxl")

    # Basic sanity checks
    print(f"Loaded shape: {df.shape}")
    print("Columns:", list(df.columns))

    required_col = "house_affiliation"
    if required_col not in df.columns:
        print(
            f"WARNING: Expected column '{required_col}' not found. "
            "Double-check the dataset columns; later steps may depend on it."
        )

    # Save to CSV
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Saved CSV to: {out_path}")


if __name__ == "__main__":
    main()
