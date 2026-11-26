# Customer Churn Prediction

An end-to-end machine learning project that predicts which telecom customers are likely to cancel, with model comparison, explainability (SHAP) and an interactive Streamlit app.

## Project structure

```
app/          Streamlit web app
data/         Dataset (churn.csv)
models/       Trained model + evaluation plots
notebooks/    Exploratory analysis
src/          Data generation and training code
```

## Quick start

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (use: source venv/bin/activate on Mac/Linux)
pip install -r requirements.txt

python src/generate_data.py    # creates data/churn.csv (skip if you use your own data)
python src/train.py            # trains models, saves best one + plots
streamlit run app/streamlit_app.py
```

## Using a real dataset

Download the *Telco Customer Churn* dataset from Kaggle, save it as `data/churn.csv`, and make sure it has the columns used in `src/train.py` (`tenure`, `MonthlyCharges`, `TotalCharges`, `Contract`, `InternetService`, etc. and a `Churn` Yes/No target).

## Approach

1. Preprocess: scale numeric features, one-hot encode categoricals.
2. Compare Logistic Regression, Gradient Boosting and XGBoost using ROC-AUC on a stratified hold-out set.
3. Save the best pipeline with joblib.
4. Explain predictions using SHAP.
5. Serve predictions in a Streamlit app with risk levels.

## Ideas to extend

- Hyperparameter tuning with Optuna
- Class imbalance handling (SMOTE / class weights)
- Threshold tuning based on retention cost vs. customer lifetime value
- Deploy on Streamlit Community Cloud

## Tech stack

Python, pandas, scikit-learn, XGBoost, SHAP, Streamlit
