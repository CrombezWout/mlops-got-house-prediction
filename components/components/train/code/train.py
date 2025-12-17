#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import joblib
import pandas as pd
import mlflow

from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression


def _resolve_csv(input_path: Path) -> Path:
    # Supports either a CSV file path or a folder (MLTable mounted) containing a CSV
    if input_path.is_file() and input_path.suffix.lower() == ".csv":
        return input_path
    if input_path.is_dir():
        csvs = list(input_path.rglob("*.csv"))
        if not csvs:
            raise FileNotFoundError(f"No CSV found under: {input_path}")
        return csvs[0]
    raise FileNotFoundError(f"Input path is neither a CSV nor a folder: {input_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str, required=True)
    parser.add_argument("--model_output", type=str, required=True)
    parser.add_argument("--metrics_output", type=str, required=True)
    parser.add_argument("--target_col", type=str, default="house_affiliation")
    args = parser.parse_args()

    train_path = _resolve_csv(Path(args.train_data))
    df = pd.read_csv(train_path)

    target = args.target_col
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in training data.")

    y = df[target].astype(str).fillna("UNKNOWN")
    X = df.drop(columns=[target])

    # Robust preprocessing for mixed columns: impute + onehot everything
    cols = list(X.columns)
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cols,
            )
        ],
        remainder="drop",
    )

    model = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=250)),
        ]
    )

    # Internal validation (stratify only if safe)
    counts = y.value_counts()
    strat = y if int(counts.min()) >= 2 else None

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=strat
    )

    model.fit(X_tr, y_tr)
    preds = model.predict(X_val)

    acc = float(accuracy_score(y_val, preds))
    f1 = float(f1_score(y_val, preds, average="weighted"))

    # Log metrics to MLflow
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_weighted", f1)
    
    # Generate and log classification report
    report = classification_report(y_val, preds, output_dict=True)
    for label, metrics in report.items():
        if isinstance(metrics, dict):
            for metric_name, value in metrics.items():
                mlflow.log_metric(f"{label}_{metric_name}", value)
    
    # Log overall metrics
    mlflow.log_metric("macro_avg_precision", report['macro avg']['precision'])
    mlflow.log_metric("macro_avg_recall", report['macro avg']['recall'])
    mlflow.log_metric("macro_avg_f1", report['macro avg']['f1-score'])
    
    print(f"Validation Accuracy: {acc:.4f}")
    print(f"Validation F1 (weighted): {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_val, preds))

    # Save model
    model_dir = Path(args.model_output)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.joblib"
    joblib.dump(model, model_path)

    # Save metrics
    metrics_dir = Path(args.metrics_output)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    (metrics_dir / "metrics.json").write_text(
        f'{{"accuracy": {acc}, "f1_weighted": {f1}}}',
        encoding="utf-8",
    )

    print("Saved model to:", model_path)
    print("Metrics:", {"accuracy": acc, "f1_weighted": f1})


if __name__ == "__main__":
    main()