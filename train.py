"""
train.py
End-to-end training pipeline for Customer Churn Prediction.

Usage
-----
    python train.py                   # uses synthetic data
    python train.py --csv data/your_data.csv
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from utils.data_generator import generate_churn_dataset
from utils.preprocessing import build_feature_matrix
from utils.models import (
    train_all, evaluate_all, metrics_dataframe,
    get_feature_importance, save_model,
)


def main(csv_path: str | None = None):
    print("=" * 60)
    print("  Customer Churn Prediction — Training Pipeline")
    print("=" * 60)

    # ── 1. Load / generate data ───────────────────────────────────────────
    if csv_path and Path(csv_path).exists():
        print(f"\n[1/5] Loading data from {csv_path}…")
        df = pd.read_csv(csv_path)
    else:
        print("\n[1/5] Generating synthetic telecom dataset (5 000 customers)…")
        df = generate_churn_dataset(5000)
        out = Path("data/telecom_churn.csv")
        out.parent.mkdir(exist_ok=True)
        df.to_csv(out, index=False)
        print(f"      Saved → {out}")

    print(f"      Rows: {len(df):,}  |  Churn rate: {df['churn'].mean():.1%}")

    # ── 2. Preprocess ─────────────────────────────────────────────────────
    print("\n[2/5] Preprocessing (clean → engineer → encode → split → scale)…")
    data = build_feature_matrix(df, test_size=0.20, scale=True)
    print(f"      Train: {data['X_train'].shape}  |  Test: {data['X_test'].shape}")
    print(f"      Features: {len(data['feature_names'])}")

    # ── 3. Train ──────────────────────────────────────────────────────────
    print("\n[3/5] Training models…")
    trained = train_all(data["X_train"], data["y_train"])

    # ── 4. Evaluate ───────────────────────────────────────────────────────
    print("\n[4/5] Evaluating models on hold-out test set…")
    results = evaluate_all(trained, data["X_test"], data["y_test"])
    summary = metrics_dataframe(results)

    print("\n" + "─" * 60)
    print(summary.to_string(index=True))
    print("─" * 60)

    # ── 5. Save artefacts ─────────────────────────────────────────────────
    print("\n[5/5] Saving models and results…")
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)

    for name, model in trained.items():
        fname = name.lower().replace(" ", "_")
        save_model(model, str(models_dir / f"{fname}.joblib"))

    # Save scaler
    if data["scaler"]:
        import joblib
        joblib.dump(data["scaler"], str(models_dir / "scaler.joblib"))
        print(f"Scaler saved → {models_dir}/scaler.joblib")

    # Save feature names
    with open(models_dir / "feature_names.json", "w") as f:
        json.dump(data["feature_names"], f)

    # Save summary CSV
    summary.to_csv(outputs_dir / "model_comparison.csv")
    print(f"Comparison saved → {outputs_dir}/model_comparison.csv")

    # Save best model's feature importance
    best_name = summary.iloc[0]["Model"]
    best_model = trained[best_name]
    fi = get_feature_importance(best_model, data["feature_names"])
    if not fi.empty:
        fi.to_csv(outputs_dir / "feature_importance.csv", index=False)
        print(f"Feature importance saved → {outputs_dir}/feature_importance.csv")
        print(f"\nTop 10 features ({best_name}):")
        print(fi.head(10).to_string(index=False))

    print("\n✅ Training complete!")
    print(f"   Best model : {best_name}")
    print(f"   ROC AUC    : {results[best_name]['roc_auc']:.4f}")
    print(f"   F1 Score   : {results[best_name]['f1']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train churn prediction models")
    parser.add_argument("--csv", type=str, default=None, help="Path to custom CSV dataset")
    args = parser.parse_args()
    main(args.csv)
