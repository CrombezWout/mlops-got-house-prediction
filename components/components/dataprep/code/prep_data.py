#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


def _resolve_csv(input_path: Path) -> Path:
    if input_path.is_file() and input_path.suffix.lower() == ".csv":
        return input_path
    if input_path.is_dir():
        csvs = list(input_path.rglob("*.csv"))
        if not csvs:
            raise FileNotFoundError(f"No CSV found under: {input_path}")
        return csvs[0]
    raise FileNotFoundError(f"Input path is neither a CSV nor a folder: {input_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input_data", required=True)
    p.add_argument("--train_output", required=True)
    p.add_argument("--test_output", required=True)
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--random_state", type=int, default=42)
    args = p.parse_args()

    df = pd.read_csv(_resolve_csv(Path(args.input_data)))

    target_col = "house_affiliation"
    if target_col not in df.columns:
        raise ValueError(f"Missing target column '{target_col}'.")

    y = df[target_col].astype(str).fillna("UNKNOWN")
    counts = y.value_counts()
    n_classes = int(counts.shape[0])
    n_test = int(round(len(df) * float(args.test_size)))
    can_stratify = int(counts.min()) >= 2 and n_test >= n_classes

    strat = y if can_stratify else None
    if strat is None:
        print("WARNING: Falling back to non-stratified split (rare classes).")

    train_df, test_df = train_test_split(
        df,
        test_size=float(args.test_size),
        random_state=int(args.random_state),
        stratify=strat,
    )

    train_dir = Path(args.train_output); train_dir.mkdir(parents=True, exist_ok=True)
    test_dir = Path(args.test_output); test_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(train_dir / "train.csv", index=False)
    test_df.to_csv(test_dir / "test.csv", index=False)

    print("Train shape:", train_df.shape)
    print("Test shape :", test_df.shape)


if __name__ == "__main__":
    main()