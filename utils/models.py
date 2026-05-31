"""
utils/models.py
Model definitions, training, and evaluation for Customer Churn Prediction.

Models
------
- Logistic Regression  (baseline)
- Random Forest
- XGBoost
- Gradient Boosting
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, average_precision_score,
)
from xgboost import XGBClassifier

# ── Model Definitions ─────────────────────────────────────────────────────────

def get_models() -> dict:
    """Return a dict of model_name → sklearn-compatible estimator."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=10,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=3,          # handles class imbalance
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            subsample=0.8, random_state=42
        ),
    }


# ── Training ──────────────────────────────────────────────────────────────────

def train_model(model, X_train, y_train):
    """Fit and return the trained model."""
    model.fit(X_train, y_train)
    return model


def train_all(X_train, y_train) -> dict:
    """Train every model and return a dict of name → fitted model."""
    models = get_models()
    trained = {}
    for name, model in models.items():
        print(f"  Training {name}…")
        trained[name] = train_model(model, X_train, y_train)
        print(f"  ✅ {name} done")
    return trained


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, threshold: float = 0.5) -> dict:
    """
    Evaluate a trained model on test data.
    Returns a comprehensive metrics dict.
    """
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_prob)

    return {
        "accuracy"         : round(accuracy_score(y_test, y_pred), 4),
        "precision"        : round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall"           : round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1"               : round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc"          : round(roc_auc_score(y_test, y_prob), 4),
        "avg_precision"    : round(average_precision_score(y_test, y_prob), 4),
        "confusion_matrix" : cm.tolist(),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "fpr"              : fpr.tolist(),
        "tpr"              : tpr.tolist(),
        "precision_curve"  : precision_curve.tolist(),
        "recall_curve"     : recall_curve.tolist(),
        "y_prob"           : y_prob.tolist(),
        "y_pred"           : y_pred.tolist(),
        "classification_report": classification_report(y_test, y_pred),
    }


def evaluate_all(trained_models: dict, X_test, y_test) -> dict:
    """Evaluate every trained model and return results dict."""
    results = {}
    for name, model in trained_models.items():
        results[name] = evaluate_model(model, X_test, y_test)
    return results


def metrics_dataframe(results: dict) -> pd.DataFrame:
    """Build a tidy summary DataFrame from the evaluate_all results dict."""
    rows = []
    for name, r in results.items():
        rows.append({
            "Model"        : name,
            "Accuracy"     : r["accuracy"],
            "Precision"    : r["precision"],
            "Recall"       : r["recall"],
            "F1 Score"     : r["f1"],
            "ROC AUC"      : r["roc_auc"],
            "Avg Precision": r["avg_precision"],
        })
    df = pd.DataFrame(rows).sort_values("ROC AUC", ascending=False).reset_index(drop=True)
    df.index += 1
    return df


# ── Feature Importance ────────────────────────────────────────────────────────

def get_feature_importance(model, feature_names: list) -> pd.DataFrame:
    """
    Extract feature importances from tree-based models or
    coefficients from linear models.
    """
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        return pd.DataFrame()

    df = pd.DataFrame({
        "Feature"   : feature_names,
        "Importance": importances,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    return df


# ── Persistence ───────────────────────────────────────────────────────────────

def save_model(model, path: str):
    """Persist a trained model to disk."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print(f"Model saved → {path}")


def load_model(path: str):
    """Load a persisted model from disk."""
    return joblib.load(path)
