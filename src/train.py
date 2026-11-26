"""Train, evaluate and save the churn model plus evaluation/SHAP plots."""
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
try:
    from sklearn.ensemble import GradientBoostingClassifier
except ImportError:  # blocked or unavailable compiled module
    GradientBoostingClassifier = None
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:  # keeps the project runnable without xgboost
    XGBClassifier = None

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "churn.csv"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)

NUM = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT = [
    "SeniorCitizen", "Partner", "Dependents", "InternetService", "OnlineSecurity",
    "TechSupport", "Contract", "PaperlessBilling", "PaymentMethod",
]


def load():
    df = pd.read_csv(DATA)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
    y = (df["Churn"] == "Yes").astype(int)
    return df[NUM + CAT], y


def build(model) -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        ]
    )
    return Pipeline([("pre", pre), ("model", model)])


def main() -> None:
    X, y = load()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    candidates = {"Logistic Regression": LogisticRegression(max_iter=1000)}
    if GradientBoostingClassifier is not None:
        candidates["Gradient Boosting"] = GradientBoostingClassifier(random_state=42)
    
    if XGBClassifier is not None:
        candidates["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9,
            colsample_bytree=0.9, eval_metric="logloss", random_state=42,
        )

    results, fitted = {}, {}
    for name, mdl in candidates.items():
        pipe = build(mdl).fit(X_tr, y_tr)
        auc = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
        results[name], fitted[name] = auc, pipe
        print(f"{name:22s} ROC-AUC = {auc:.4f}")

    best = max(results, key=results.get)
    pipe = fitted[best]
    print(f"\nBest model: {best}\n")
    print(classification_report(y_te, pipe.predict(X_te), target_names=["Stayed", "Churned"]))

    joblib.dump(pipe, MODELS / "churn_model.joblib")
    pd.Series(results).to_csv(MODELS / "model_scores.csv", header=["roc_auc"])

    # Evaluation plots
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    RocCurveDisplay.from_estimator(pipe, X_te, y_te, ax=ax[0])
    ConfusionMatrixDisplay.from_estimator(pipe, X_te, y_te, ax=ax[1], colorbar=False)
    ax[0].set_title(f"ROC curve ({best})")
    ax[1].set_title("Confusion matrix")
    fig.tight_layout()
    fig.savefig(MODELS / "evaluation.png", dpi=130)

    # Explainability: SHAP if available, else permutation importance
    try:
        import shap

        names = pipe.named_steps["pre"].get_feature_names_out()
        Xt_tr = pipe.named_steps["pre"].transform(X_tr)
        Xt_te = pipe.named_steps["pre"].transform(X_te)
        explainer = shap.Explainer(pipe.named_steps["model"], Xt_tr)
        sv = explainer(Xt_te[:500])
        shap.summary_plot(sv, Xt_te[:500], feature_names=names, show=False)
        plt.tight_layout()
        plt.savefig(MODELS / "shap_summary.png", dpi=130, bbox_inches="tight")
        print("Saved SHAP summary plot.")
    except ImportError:
        from sklearn.inspection import permutation_importance

        print("SHAP not installed; using permutation importance instead.")
        r = permutation_importance(pipe, X_te, y_te, scoring="roc_auc", n_repeats=5, random_state=42)
        imp = pd.Series(r.importances_mean, index=X_te.columns).sort_values()
        plt.figure(figsize=(7, 5))
        imp.plot.barh()
        plt.title("Permutation importance (ROC-AUC drop)")
        plt.tight_layout()
        plt.savefig(MODELS / "feature_importance.png", dpi=130)


if __name__ == "__main__":
    main()
