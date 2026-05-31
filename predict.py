"""
predict.py
Load saved models and predict churn for new customer records.

Usage
-----
    python predict.py --csv data/new_customers.csv --model xgboost
    python predict.py --interactive
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from utils.preprocessing import clean_data, engineer_features, encode_features


MODELS_DIR = Path("models")


def load_artifacts(model_name: str = "xgboost"):
    """Load model, scaler, and feature names."""
    fname = model_name.lower().replace(" ", "_") + ".joblib"
    model_path = MODELS_DIR / fname

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run train.py first."
        )

    model   = joblib.load(model_path)
    scaler  = joblib.load(MODELS_DIR / "scaler.joblib")

    with open(MODELS_DIR / "feature_names.json") as f:
        feature_names = json.load(f)

    return model, scaler, feature_names


def predict(df: pd.DataFrame, model, scaler, feature_names: list) -> pd.DataFrame:
    """Preprocess and predict churn probability for a DataFrame."""
    df_clean = clean_data(df.copy())
    df_eng   = engineer_features(df_clean)
    df_enc   = encode_features(df_eng)

    # Align columns with training features
    X = df_enc.reindex(columns=feature_names, fill_value=0)
    X_scaled = scaler.transform(X.values)

    y_prob = model.predict_proba(X_scaled)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    result = df.copy()
    result["churn_probability"] = np.round(y_prob, 4)
    result["churn_prediction"]  = y_pred
    result["risk_level"] = pd.cut(
        y_prob,
        bins=[-0.001, 0.3, 0.6, 1.001],
        labels=["Low", "Medium", "High"],
    )
    return result


def interactive_predict(model, scaler, feature_names):
    """CLI wizard to predict churn for a single customer."""
    print("\n── Interactive Churn Predictor ──────────────────────────")
    print("Enter customer details (press Enter for defaults):\n")

    record = {
        "tenure_months"    : int(input("Tenure months [12]: ").strip() or 12),
        "monthly_charges"  : float(input("Monthly charges [65.5]: ").strip() or 65.5),
        "total_charges"    : float(input("Total charges [786.0]: ").strip() or 786.0),
        "contract"         : input("Contract [Month-to-month / One year / Two year]: ").strip() or "Month-to-month",
        "internet_service" : input("Internet service [DSL / Fiber optic / No]: ").strip() or "Fiber optic",
        "payment_method"   : input("Payment method [Electronic check / Mailed check / Bank transfer (automatic) / Credit card (automatic)]: ").strip() or "Electronic check",
        "gender"           : input("Gender [Male / Female]: ").strip() or "Male",
        "senior_citizen"   : int(input("Senior citizen [0 / 1]: ").strip() or 0),
        "partner"          : input("Partner [Yes / No]: ").strip() or "No",
        "dependents"       : input("Dependents [Yes / No]: ").strip() or "No",
        "phone_service"    : "Yes",
        "multiple_lines"   : "No",
        "online_security"  : "No",
        "online_backup"    : "No",
        "device_protection": "No",
        "tech_support"     : "No",
        "streaming_tv"     : "No",
        "streaming_movies" : "No",
        "paperless_billing": "Yes",
    }

    df = pd.DataFrame([record])
    result = predict(df, model, scaler, feature_names)

    prob = result["churn_probability"].iloc[0]
    risk = result["risk_level"].iloc[0]

    print("\n── Prediction Result ───────────────────────────────────")
    print(f"  Churn Probability : {prob:.1%}")
    print(f"  Risk Level        : {risk}")
    print(f"  Prediction        : {'⚠️  LIKELY TO CHURN' if prob >= 0.5 else '✅ LIKELY TO STAY'}")
    print("────────────────────────────────────────────────────────\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--model", type=str, default="xgboost")
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    model, scaler, feature_names = load_artifacts(args.model)

    if args.interactive:
        interactive_predict(model, scaler, feature_names)
    elif args.csv:
        df = pd.read_csv(args.csv)
        result = predict(df, model, scaler, feature_names)
        out = Path("outputs/predictions.csv")
        result.to_csv(out, index=False)
        print(f"Predictions saved → {out}")
        print(result[["churn_probability", "churn_prediction", "risk_level"]].head(10))
    else:
        print("Use --interactive or --csv <path>. Run train.py first.")
