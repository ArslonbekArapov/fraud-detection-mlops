"""FastAPI service that serves the trained fraud model.

Run locally:
    uvicorn fraud_detection.api.main:app --reload
Then open http://127.0.0.1:8000/docs for interactive documentation.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from fraud_detection import __version__
from fraud_detection.api.schemas import (
    BatchRequest,
    BatchResponse,
    HealthResponse,
    ModelInfo,
    PredictionResponse,
    Transaction,
)
from fraud_detection.config import MODEL_FILE
from fraud_detection.predict import FraudModel, ModelNotFoundError

logger = logging.getLogger("fraud_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at start-up, not on every request.
    try:
        app.state.model = FraudModel.load(MODEL_FILE)
        logger.info(
            "Loaded model %s (threshold=%.3f)",
            app.state.model.model_name,
            app.state.model.threshold,
        )
    except ModelNotFoundError as exc:
        app.state.model = None
        logger.error("%s", exc)
    yield


app = FastAPI(
    title="Fraud Detection API",
    version=__version__,
    description="Scores credit card transactions with a gradient-boosted fraud model.",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    logger.info("%s %s -> %d (%.1f ms)", request.method, request.url.path, response.status_code, ms)
    response.headers["X-Process-Time-ms"] = f"{ms:.1f}"
    return response


def _model(request: Request) -> FraudModel:
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train it with `make train`.")
    return model


def _score(model: FraudModel, txs: list[Transaction]) -> list[PredictionResponse]:
    try:
        preds = model.predict([t.model_dump() for t in txs])
    except Exception as exc:  # pragma: no cover - defensive, logged for debugging
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from exc
    return [
        PredictionResponse(
            fraud_probability=p.fraud_probability,
            is_fraud=p.is_fraud,
            threshold=model.threshold,
            model_name=model.model_name,
            model_version=model.version,
        )
        for p in preds
    ]


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    loaded = getattr(request.app.state, "model", None) is not None
    return HealthResponse(status="ok" if loaded else "degraded", model_loaded=loaded)


@app.get("/model/info", response_model=ModelInfo)
def model_info(request: Request) -> ModelInfo:
    m = _model(request)
    return ModelInfo(
        model_name=m.model_name,
        model_version=m.version,
        threshold=m.threshold,
        trained_at=m.trained_at,
        test_metrics={k: float(v) for k, v in m.test_metrics.items()},
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(tx: Transaction, request: Request) -> PredictionResponse:
    return _score(_model(request), [tx])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest, request: Request) -> BatchResponse:
    return BatchResponse(predictions=_score(_model(request), batch.transactions))
