"""Request/response models. Pydantic validates every request automatically."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, create_model

from fraud_detection.config import PCA_FEATURES

_pca_fields = {
    name: (float, Field(..., description=f"PCA component {name}")) for name in PCA_FEATURES
}

_TransactionBase = create_model(
    "_TransactionBase",
    Time=(float, Field(..., ge=0, description="Seconds since the first transaction")),
    Amount=(float, Field(..., ge=0, description="Transaction amount")),
    **_pca_fields,
)


class Transaction(_TransactionBase):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {"Time": 406.0, "Amount": 0.0, **{f: 0.0 for f in PCA_FEATURES}}
        },
    )


class PredictionResponse(BaseModel):
    fraud_probability: float = Field(..., ge=0, le=1)
    is_fraud: bool
    threshold: float
    model_name: str
    model_version: str


class BatchRequest(BaseModel):
    transactions: list[Transaction] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_name: str
    model_version: str
    threshold: float
    trained_at: str | None
    test_metrics: dict[str, float]
