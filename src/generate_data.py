"""Generate a synthetic telecom customer dataset with realistic churn patterns.

Replace data/churn.csv with a real dataset (e.g. the IBM/Kaggle Telco Customer
Churn data) if you have one; the training pipeline expects the same columns.
"""
import numpy as np
import pandas as pd
from pathlib import Path


def generate(n: int = 7000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.22, 0.23])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22])
    tenure = np.where(
        contract == "Month-to-month",
        rng.integers(1, 40, n),
        rng.integers(6, 73, n),
    )
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"], n, p=[0.34, 0.2, 0.22, 0.24]
    )
    senior = rng.choice([0, 1], n, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], n)
    dependents = rng.choice(["Yes", "No"], n, p=[0.3, 0.7])
    tech_support = np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n, p=[0.35, 0.65]))
    online_security = np.where(internet == "No", "No internet service", rng.choice(["Yes", "No"], n, p=[0.35, 0.65]))
    paperless = rng.choice(["Yes", "No"], n, p=[0.6, 0.4])

    base = np.select([internet == "DSL", internet == "Fiber optic", internet == "No"], [45, 85, 20])
    monthly = np.round(base + rng.normal(0, 8, n), 2).clip(18, 120)
    total = np.round(monthly * tenure + rng.normal(0, 30, n), 2).clip(18, None)

    # Churn probability driven by realistic factors
    z = (
        -1.2
        + 1.3 * (contract == "Month-to-month")
        - 1.1 * (contract == "Two year")
        + 0.7 * (internet == "Fiber optic")
        + 0.6 * (payment == "Electronic check")
        + 0.3 * senior
        + 0.25 * (paperless == "Yes")
        + 0.5 * (tech_support == "No")
        + 0.4 * (online_security == "No")
        - 0.035 * tenure
        + 0.008 * (monthly - 65)
        - 0.2 * (partner == "Yes")
        - 0.25 * (dependents == "Yes")
    )
    p = 1 / (1 + np.exp(-z))
    churn = np.where(rng.random(n) < p, "Yes", "No")

    return pd.DataFrame(
        {
            "customerID": [f"CUST-{i:05d}" for i in range(n)],
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "TechSupport": tech_support,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "Churn": churn,
        }
    )


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "churn.csv"
    df = generate()
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows to {out} | churn rate = {(df.Churn == 'Yes').mean():.1%}")
