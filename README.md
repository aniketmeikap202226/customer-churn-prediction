# 📉 Customer Churn Prediction

An end-to-end machine learning project that predicts which telecom customers are likely to cancel their service. It compares several models, explains predictions with SHAP, and serves predictions through a FastAPI endpoint, a Docker setup and an interactive Streamlit app.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-boosting-green)
![Streamlit](https://img.shields.io/badge/Streamlit-app-red)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED)

## Demo

### Streamlit app

![Customer Churn Predictor app](screenshots/app.png)

### REST API (FastAPI docs)

![FastAPI docs](screenshots/api.png)

### Model evaluation and explainability

![ROC curve and confusion matrix](models/evaluation.png)

![SHAP feature impact](models/shap_summary.png)

## Features

- **Data pipeline:** synthetic telecom dataset generator, plus a preprocessing pipeline (scaling and one-hot encoding).
- **Model comparison:** Logistic Regression, Gradient Boosting and XGBoost evaluated on a stratified hold-out set.
- **Explainability:** SHAP summary plot showing which features push a customer toward or away from churning.
- **Interactive app:** enter customer details in Streamlit and get a churn probability with a Low / Medium / High risk message.
- **REST API:** FastAPI service with single and batch prediction endpoints, input validation and auto-generated docs.
- **Docker:** containerised API and Streamlit demo, runnable together with one command.
- **Reproducible:** one command to generate data, one to train, one to launch the app.

## Results

Evaluated on a 20% stratified test set (1,400 customers):

| Model | ROC-AUC |
|---|---|
| **Logistic Regression** | **0.811** |
| Gradient Boosting | 0.801 |
| XGBoost | 0.795 |

Best model (Logistic Regression) classification report:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Stayed | 0.75 | 0.83 | 0.79 |
| Churned | 0.67 | 0.56 | 0.61 |

> **Note:** The dataset is synthetic and follows fairly linear rules, which is why the simple model performs best. On real-world data (for example, the Kaggle *Telco Customer Churn* dataset), tree-based models like XGBoost are often competitive or better.

## Project Structure

```
customer-churn-prediction/
├── api/
│   └── main.py              # FastAPI service
├── app/
│   └── streamlit_app.py     # Streamlit web app
├── data/
│   └── churn.csv            # Dataset
├── models/                  # Trained model and evaluation plots
├── notebooks/
│   └── 01_eda.ipynb         # Exploratory data analysis
├── screenshots/             # Images used in this README
├── src/
│   ├── generate_data.py     # Synthetic dataset generator
│   ├── predict.py           # Shared prediction helpers
│   └── train.py             # Training, evaluation and SHAP
├── Dockerfile               # API image
├── Dockerfile.streamlit     # Streamlit demo image
├── docker-compose.yml       # Runs API + demo together
├── requirements.txt
├── requirements-api.txt     # Lightweight deps for the API image
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/aniketmeikap202226/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. (Optional) Regenerate the dataset

```bash
python src/generate_data.py
```

### 4. Train the model

```bash
python src/train.py
```

This trains all models, prints the metrics, saves the best pipeline to `models/churn_model.joblib`, and writes the evaluation and SHAP plots to `models/`.

### 5. Launch the app

```bash
python -m streamlit run app/streamlit_app.py
```

Then open **http://localhost:8501** in your browser.

## Using Your Own Data

Replace `data/churn.csv` with your own file, such as the Kaggle *Telco Customer Churn* dataset. It needs the columns used in `src/train.py`:

- Numeric: `tenure`, `MonthlyCharges`, `TotalCharges`
- Categorical: `SeniorCitizen`, `Partner`, `Dependents`, `InternetService`, `OnlineSecurity`, `TechSupport`, `Contract`, `PaperlessBilling`, `PaymentMethod`
- Target: `Churn` (`Yes` / `No`)

Adjust the `NUM` and `CAT` lists at the top of `train.py` if your columns differ.

## How It Works

1. **Preprocess:** scale numeric features and one-hot encode categorical features inside a scikit-learn `Pipeline`, so the app applies exactly the same transformations as training.
2. **Train and compare:** fit each candidate model and score it by ROC-AUC on the hold-out set.
3. **Select and save:** keep the best pipeline with `joblib`.
4. **Explain:** compute SHAP values to show which features drive predictions (a permutation-importance plot is used as a fallback if SHAP is unavailable).
5. **Serve:** the Streamlit app loads the saved pipeline and returns a churn probability for a single customer.

## REST API (FastAPI)

```bash
python -m uvicorn api.main:app --reload
```

Interactive docs: **http://localhost:8000/docs**

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Service and model status |
| `/predict` | POST | Churn probability for one customer |
| `/predict/batch` | POST | Churn probability for a list of customers |

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"tenure": 3, "MonthlyCharges": 85.0, "SeniorCitizen": 0, "Partner": "No",
       "Dependents": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No",
       "TechSupport": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
       "PaymentMethod": "Electronic check"}'
```

Example response:

```json
{"churn_probability": 0.9234, "risk_level": "High"}
```

## Docker

Train the model first (`python src/train.py`) so `models/churn_model.joblib` exists, then:

```bash
docker compose up --build
```

- API: http://localhost:8000/docs
- Streamlit demo: http://localhost:8501

Or run just the API:

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

## Troubleshooting

- **`streamlit` command blocked on Windows** ("Application Control policy has blocked this file"): run it through Python instead: `python -m streamlit run app/streamlit_app.py`.
- **Model not found in the app:** run `python src/train.py` first.
- **Version errors when loading the model:** retrain on your machine so the saved model matches your installed scikit-learn version.

## Future Improvements

- Hyperparameter tuning with Optuna
- Class imbalance handling (SMOTE or class weights)
- Decision-threshold tuning based on retention cost versus customer lifetime value
- Per-customer SHAP explanations inside the app
- Cloud deployment (Streamlit Community Cloud for the demo, Render or Cloud Run for the API)
- CI with GitHub Actions (tests and Docker build)

## Tech Stack

Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, Matplotlib, Streamlit, FastAPI, Uvicorn, Docker, joblib

## Author

**Aniket Meikap**
GitHub: [@aniketmeikap202226](https://github.com/aniketmeikap202226)
