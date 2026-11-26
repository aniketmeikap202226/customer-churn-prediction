"""FastAPI service exposing the churn model.

Run locally:   uvicorn api.main:app --reload
Interactive docs:  http://localhost:8000/docs
"""
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.predict import MODEL_PATH, load_model, predict  # noqa: E402

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        state["model"] = load_model()
    yield
    state.clear()


app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict the probability that a telecom customer will churn.",
    version="1.0.0",
    lifespan=lifespan,
)

YesNo = Literal["Yes", "No"]


class Customer(BaseModel):
    tenure: int = Field(..., ge=0, le=120, description="Months as a customer")
    MonthlyCharges: float = Field(..., ge=0)
    TotalCharges: float | None = Field(None, ge=0, description="Defaults to MonthlyCharges x tenure")
    SeniorCitizen: Literal[0, 1] = 0
    Partner: YesNo
    Dependents: YesNo
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer", "Credit card"]

    model_config = {
        "json_schema_extra": {
            "example": {
                "tenure": 3, "MonthlyCharges": 85.0, "SeniorCitizen": 0, "Partner": "No",
                "Dependents": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No",
                "TechSupport": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
            }
        }
    }


class Prediction(BaseModel):
    churn_probability: float
    risk_level: Literal["Low", "Medium", "High"]


def get_model():
    if "model" not in state:
        raise HTTPException(503, "Model not loaded. Run `python src/train.py` first.")
    return state["model"]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict", response_model=Prediction)
def predict_one(customer: Customer):
    return predict(get_model(), [customer.model_dump()])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(customers: list[Customer]):
    if not customers:
        raise HTTPException(422, "Send at least one customer.")
    return predict(get_model(), [c.model_dump() for c in customers])
