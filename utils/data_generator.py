"""
utils/data_generator.py
Generates a realistic synthetic telecom customer churn dataset.
Run this script directly to create data/telecom_churn.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

def generate_churn_dataset(n_samples: int = 5000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic telecom churn dataset with realistic feature distributions.

    Features
    --------
    Demographics : gender, senior_citizen, partner, dependents
    Services     : phone_service, multiple_lines, internet_service, online_security,
                   online_backup, device_protection, tech_support, streaming_tv,
                   streaming_movies
    Account      : contract, paperless_billing, payment_method,
                   tenure_months, monthly_charges, total_charges
    Target       : churn (0 = stayed, 1 = churned)
    """
    rng = np.random.default_rng(random_state)

    n = n_samples

    # ── Demographics ────────────────────────────────────────────────────────
    gender           = rng.choice(["Male", "Female"], n)
    senior_citizen   = rng.choice([0, 1], n, p=[0.84, 0.16])
    partner          = rng.choice(["Yes", "No"], n)
    dependents       = rng.choice(["Yes", "No"], n, p=[0.30, 0.70])

    # ── Contract & Account ───────────────────────────────────────────────────
    contract         = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.24, 0.21])
    tenure_months    = np.where(
        contract == "Month-to-month",
        rng.integers(1, 30,  n),
        np.where(contract == "One year",
                 rng.integers(12, 36, n),
                 rng.integers(24, 72, n))
    )
    paperless_billing = rng.choice(["Yes", "No"], n, p=[0.59, 0.41])
    payment_method   = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        n, p=[0.34, 0.23, 0.22, 0.21]
    )

    # ── Services ─────────────────────────────────────────────────────────────
    phone_service    = rng.choice(["Yes", "No"], n, p=[0.90, 0.10])
    multiple_lines   = np.where(
        phone_service == "No", "No phone service",
        rng.choice(["Yes", "No"], n)
    )
    internet_service = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22])

    def internet_addon(p_yes=0.5):
        return np.where(
            internet_service == "No", "No internet service",
            rng.choice(["Yes", "No"], n, p=[p_yes, 1-p_yes])
        )

    online_security   = internet_addon(0.29)
    online_backup     = internet_addon(0.34)
    device_protection = internet_addon(0.34)
    tech_support      = internet_addon(0.29)
    streaming_tv      = internet_addon(0.44)
    streaming_movies  = internet_addon(0.44)

    # ── Charges ──────────────────────────────────────────────────────────────
    base_charge = np.where(internet_service == "Fiber optic", 70, np.where(internet_service == "DSL", 45, 20))
    addon_charge = (
        (online_security   == "Yes").astype(int) * 8  +
        (online_backup     == "Yes").astype(int) * 8  +
        (device_protection == "Yes").astype(int) * 8  +
        (tech_support      == "Yes").astype(int) * 8  +
        (streaming_tv      == "Yes").astype(int) * 10 +
        (streaming_movies  == "Yes").astype(int) * 10 +
        (multiple_lines    == "Yes").astype(int) * 12
    )
    monthly_charges = base_charge + addon_charge + rng.normal(0, 5, n)
    monthly_charges = np.clip(monthly_charges, 18, 120).round(2)
    total_charges   = (monthly_charges * tenure_months + rng.normal(0, 20, n)).round(2)
    total_charges   = np.clip(total_charges, 18, None)

    # ── Churn Label (realistic correlations) ─────────────────────────────────
    churn_logit = (
        -3.0
        + 2.0  * (contract == "Month-to-month").astype(float)
        + 1.2  * (internet_service == "Fiber optic").astype(float)
        + 0.8  * (payment_method == "Electronic check").astype(float)
        + 0.5  * (online_security == "No").astype(float)
        + 0.5  * (tech_support == "No").astype(float)
        - 0.05 * tenure_months
        + 0.03 * monthly_charges
        + 0.4  * (senior_citizen == 1).astype(float)
        - 0.4  * (partner == "Yes").astype(float)
        - 0.3  * (dependents == "Yes").astype(float)
        + rng.normal(0, 0.5, n)
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churn      = (rng.uniform(0, 1, n) < churn_prob).astype(int)

    df = pd.DataFrame({
        "customer_id"       : [f"C{str(i).zfill(5)}" for i in range(n)],
        "gender"            : gender,
        "senior_citizen"    : senior_citizen,
        "partner"           : partner,
        "dependents"        : dependents,
        "tenure_months"     : tenure_months,
        "phone_service"     : phone_service,
        "multiple_lines"    : multiple_lines,
        "internet_service"  : internet_service,
        "online_security"   : online_security,
        "online_backup"     : online_backup,
        "device_protection" : device_protection,
        "tech_support"      : tech_support,
        "streaming_tv"      : streaming_tv,
        "streaming_movies"  : streaming_movies,
        "contract"          : contract,
        "paperless_billing" : paperless_billing,
        "payment_method"    : payment_method,
        "monthly_charges"   : monthly_charges,
        "total_charges"     : total_charges,
        "churn"             : churn,
    })

    return df


if __name__ == "__main__":
    out = Path(__file__).parent.parent / "data" / "telecom_churn.csv"
    out.parent.mkdir(exist_ok=True)
    df = generate_churn_dataset(5000)
    df.to_csv(out, index=False)
    print(f"Dataset saved → {out}")
    print(f"Shape  : {df.shape}")
    print(f"Churn  : {df['churn'].value_counts().to_dict()}")
    print(f"Rate   : {df['churn'].mean():.1%}")
