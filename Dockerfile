# FastAPI inference service
FROM python:3.13-slim

# libgomp is required by xgboost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY api/ api/
COPY models/churn_model.joblib models/churn_model.joblib

ENV PORT=8000
EXPOSE 8000

# Hosting platforms such as Render provide the port through $PORT
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
