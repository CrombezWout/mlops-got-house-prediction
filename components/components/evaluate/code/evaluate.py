#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def _resolve_csv(input_path: Path) -> Path:
    if input_path.is_file() and input_path.suffix.lower() == ".csv":
        return input_path
    if input_path.is_dir():
        csvs = list(input_path.rglob("*.csv"))
        if not csvs:
            raise FileNotFoundError(f"No CSV found under: {input_path}")
        return csvs[0]
    raise FileNotFoundError(f"Input path is neither a CSV nor a folder: {input_path}")


def _resolve_model(model_dir: Path) -> Path:
    # expect model.joblib inside folder
    p = model_dir / "model.joblib"
    if not p.exists():
        # fallback: search
        candidates = list(model_dir.rglob("*.joblib"))
        if not candidates:
            raise FileNotFoundError(f"No .joblib model found under: {model_dir}")
        return candidates[0]
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_data", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--metrics_output", required=True)
    ap.add_argument("--target_col", default="house_affiliation")
    args = ap.parse_args()

    df = pd.read_csv(_resolve_csv(Path(args.test_data)))
    target = args.target_col
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in test data.")

    y_true = df[target].astype(str).fillna("UNKNOWN")
    X = df.drop(columns=[target])

    model_path = _resolve_model(Path(args.model_dir))
    model = joblib.load(model_path)

    y_pred = model.predict(X)
    metrics = {
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
    }

    out_dir = Path(args.metrics_output)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "test_metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    print("Test metrics:", metrics)


if __name__ == "__main__":
    main()