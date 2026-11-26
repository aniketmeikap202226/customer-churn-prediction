"""Shared prediction helpers used by the FastAPI service (and usable anywhere else)."""
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "churn_model.joblib"

FEATURES = [
    "tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "Partner", "Dependents",
    "InternetService", "OnlineSecurity", "TechSupport", "Contract", "PaperlessBilling",
    "PaymentMethod",
]


def load_model(path: Path = MODEL_PATH):
    return joblib.load(path)


def to_frame(records: list[dict]) -> pd.DataFrame:
    """Turn raw customer dicts into the exact frame the training pipeline expects."""
    df = pd.DataFrame(records)
    if "TotalCharges" not in df or df["TotalCharges"].isna().any():
        total = df["MonthlyCharges"] * df["tenure"]
        df["TotalCharges"] = df["TotalCharges"].fillna(total) if "TotalCharges" in df else total
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int).astype(str)
    return df[FEATURES]


def risk_level(p: float) -> str:
    if p >= 0.6:
        return "High"
    if p >= 0.3:
        return "Medium"
    return "Low"


def predict(model, records: list[dict]) -> list[dict]:
    probs = model.predict_proba(to_frame(records))[:, 1]
    return [
        {"churn_probability": round(float(p), 4), "risk_level": risk_level(float(p))}
        for p in probs
    ]
