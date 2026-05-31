"""
utils/preprocessing.py
Data cleaning, feature engineering, and preprocessing pipeline
for the Customer Churn Prediction project.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


# ── Constants ────────────────────────────────────────────────────────────────

BINARY_YES_NO = [
    "partner", "dependents", "phone_service",
    "paperless_billing",
]

MULTI_CATEGORY = [
    "gender", "multiple_lines", "internet_service",
    "online_security", "online_backup", "device_protection",
    "tech_support", "streaming_tv", "streaming_movies",
    "contract", "payment_method",
]

NUMERIC = ["tenure_months", "monthly_charges", "total_charges"]

DROP_COLS = ["customer_id"]  # identifier, not a feature


# ── Cleaning ─────────────────────────────────────────────────────────────────

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning:
    - Drop ID columns
    - Coerce numeric columns
    - Drop rows with nulls in critical columns
    """
    df = df.copy()

    # Drop non-feature columns
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

    # Coerce numeric
    for col in NUMERIC:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows where target or numerics are null
    critical = NUMERIC + ["churn"]
    df.dropna(subset=[c for c in critical if c in df.columns], inplace=True)

    # Fill remaining categoricals with mode
    for col in BINARY_YES_NO + MULTI_CATEGORY:
        if col in df.columns and df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)

    return df.reset_index(drop=True)


# ── Feature Engineering ───────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features that improve model performance.
    """
    df = df.copy()

    # Tenure buckets
    df["tenure_group"] = pd.cut(
        df["tenure_months"],
        bins=[0, 12, 24, 48, 72, np.inf],
        labels=["0-1yr", "1-2yr", "2-4yr", "4-6yr", "6yr+"],
        right=False,
    ).astype(str)

    # Monthly charges bucket
    df["charge_group"] = pd.cut(
        df["monthly_charges"],
        bins=[0, 35, 65, 85, np.inf],
        labels=["Low", "Medium", "High", "Premium"],
        right=False,
    ).astype(str)

    # Avg monthly spend (total / tenure)
    df["avg_monthly_spend"] = np.where(
        df["tenure_months"] > 0,
        df["total_charges"] / df["tenure_months"],
        df["monthly_charges"],
    ).round(2)

    # Number of services subscribed
    service_cols = [
        "phone_service", "multiple_lines", "internet_service",
        "online_security", "online_backup", "device_protection",
        "tech_support", "streaming_tv", "streaming_movies",
    ]
    for col in service_cols:
        if col in df.columns:
            df[f"_has_{col}"] = (df[col] == "Yes").astype(int)

    has_cols = [c for c in df.columns if c.startswith("_has_")]
    df["num_services"] = df[has_cols].sum(axis=1)
    df.drop(columns=has_cols, inplace=True)

    # Is month-to-month?
    if "contract" in df.columns:
        df["is_month_to_month"] = (df["contract"] == "Month-to-month").astype(int)

    # Uses electronic check (higher churn risk)
    if "payment_method" in df.columns:
        df["uses_e_check"] = (df["payment_method"] == "Electronic check").astype(int)

    # Fiber optic flag
    if "internet_service" in df.columns:
        df["has_fiber"] = (df["internet_service"] == "Fiber optic").astype(int)

    return df


# ── Encoding ──────────────────────────────────────────────────────────────────

def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical features:
    - Binary Yes/No → 0/1
    - Multi-category → one-hot (drop_first=True)
    """
    df = df.copy()

    # Binary Yes/No columns
    for col in BINARY_YES_NO:
        if col in df.columns:
            df[col] = (df[col] == "Yes").astype(int)

    # gender → binary
    if "gender" in df.columns:
        df["gender"] = (df["gender"] == "Male").astype(int)

    # Remaining categorical → one-hot
    cat_cols = [c for c in df.columns if df[c].dtype == "object"]
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    return df


# ── Full Pipeline ─────────────────────────────────────────────────────────────

def build_feature_matrix(
    df: pd.DataFrame,
    target_col: str = "churn",
    test_size: float = 0.20,
    random_state: int = 42,
    scale: bool = True,
) -> dict:
    """
    End-to-end preprocessing:
      clean → engineer → encode → split → (optionally) scale

    Returns a dict with keys:
      X_train, X_test, y_train, y_test,
      scaler (or None), feature_names
    """
    df = clean_data(df)
    df = engineer_features(df)
    df = encode_features(df)

    y = df[target_col].values
    X = df.drop(columns=[target_col])

    # Ensure all columns are numeric
    X = X.select_dtypes(include=[np.number])
    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X.values, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = None
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

    return {
        "X_train"      : X_train,
        "X_test"       : X_test,
        "y_train"      : y_train,
        "y_test"       : y_test,
        "scaler"       : scaler,
        "feature_names": feature_names,
    }
