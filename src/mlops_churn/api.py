from __future__ import annotations

import os
import secrets
from functools import lru_cache
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Security
from fastapi.responses import Response
from fastapi.security import APIKeyHeader
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from mlops_churn.model import ChurnModel, load_model

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/production/model.json"))
API_KEY_ENV = "API_KEY"
ENABLE_DOCS = os.getenv("ENABLE_DOCS", "false").lower() == "true"
API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
PREDICTION_COUNTER = Counter("churn_predictions_total", "Total prediction requests")
PREDICTION_LATENCY = Histogram("churn_prediction_latency_seconds", "Prediction latency")


class ChurnFeatures(BaseModel):
    tenure_months: int = Field(ge=0, le=120)
    monthly_charges: float = Field(ge=0, le=300)
    support_tickets: int = Field(ge=0, le=50)
    late_payments: int = Field(ge=0, le=50)
    data_usage_gb: float = Field(ge=0, le=500)
    contract_type: Literal["month_to_month", "one_year", "two_year"]
    autopay: bool
    region: Literal["north", "south", "east", "west"]


class PredictionResponse(BaseModel):
    churn_probability: float
    churn_prediction: int
    model_version: str


class BatchPredictionRequest(BaseModel):
    rows: list[ChurnFeatures]


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


app = FastAPI(
    title="Churn MLOps API",
    version="0.1.0",
    description="REST API for a versioned churn classifier.",
    docs_url="/docs" if ENABLE_DOCS else None,
    redoc_url="/redoc" if ENABLE_DOCS else None,
    openapi_url="/openapi.json" if ENABLE_DOCS else None,
)


@lru_cache(maxsize=1)
def get_model() -> ChurnModel:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {MODEL_PATH}. Run `python -m mlops_churn.train --promote`."
        )
    return load_model(MODEL_PATH)


def require_api_key(provided_api_key: str | None = Security(API_KEY_HEADER)) -> None:
    expected_api_key = os.getenv(API_KEY_ENV)
    if not expected_api_key:
        raise HTTPException(status_code=503, detail="API key is not configured.")
    if not provided_api_key or not secrets.compare_digest(provided_api_key, expected_api_key):
        raise HTTPException(status_code=401, detail="Invalid API key.")


def predict_rows(rows: list[ChurnFeatures]) -> list[PredictionResponse]:
    model = get_model()
    frame = pd.DataFrame([row.model_dump() for row in rows])
    probabilities = model.predict_proba(frame)
    labels = (probabilities >= model.threshold).astype(int)
    return [
        PredictionResponse(
            churn_probability=round(float(probability), 6),
            churn_prediction=int(label),
            model_version=model.version,
        )
        for probability, label in zip(probabilities, labels, strict=True)
    ]


@app.get("/health")
def health() -> dict[str, str]:
    try:
        model = get_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "ok", "model_version": model.version}


@app.get("/metadata", dependencies=[Depends(require_api_key)])
def metadata() -> dict[str, object]:
    model = get_model()
    return {
        "model_version": model.version,
        "created_at": model.created_at,
        "metrics": model.metrics,
        "threshold": model.threshold,
        "features": model.encoder.feature_names(),
    }


@app.post("/predict", response_model=PredictionResponse, dependencies=[Depends(require_api_key)])
def predict(features: ChurnFeatures) -> PredictionResponse:
    with PREDICTION_LATENCY.time():
        PREDICTION_COUNTER.inc()
        return predict_rows([features])[0]


@app.post("/batch_predict", response_model=BatchPredictionResponse, dependencies=[Depends(require_api_key)])
def batch_predict(request: BatchPredictionRequest) -> BatchPredictionResponse:
    if not request.rows:
        raise HTTPException(status_code=400, detail="At least one row is required.")
    with PREDICTION_LATENCY.time():
        PREDICTION_COUNTER.inc(len(request.rows))
        return BatchPredictionResponse(predictions=predict_rows(request.rows))


@app.get("/metrics", dependencies=[Depends(require_api_key)])
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
