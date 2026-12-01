import pytest
from fastapi.testclient import TestClient

from fraud_detection.api import main


@pytest.fixture
def client(trained_model_path, monkeypatch):
    monkeypatch.setattr(main, "MODEL_FILE", trained_model_path)
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def client_without_model(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MODEL_FILE", tmp_path / "missing.joblib")
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    body = client.get("/model/info").json()
    assert body["model_name"] in {"logreg_balanced", "xgboost"}
    assert "pr_auc" in body["test_metrics"]


def test_predict(client, sample_transaction):
    r = client.post("/predict", json=sample_transaction)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert body["is_fraud"] == (body["fraud_probability"] >= body["threshold"])
    assert "X-Process-Time-ms" in r.headers


def test_obvious_fraud_scores_higher(client, sample_transaction):
    legit = dict(sample_transaction, V12=0.0, V14=0.0, V17=0.0)
    fraud = dict(sample_transaction, V12=-4.0, V14=-4.0, V17=-4.0)
    p_legit = client.post("/predict", json=legit).json()["fraud_probability"]
    p_fraud = client.post("/predict", json=fraud).json()["fraud_probability"]
    assert p_fraud > p_legit


def test_batch(client, sample_transaction):
    r = client.post("/predict/batch", json={"transactions": [sample_transaction] * 3})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 3


@pytest.mark.parametrize(
    "mutate",
    [
        lambda t: t.pop("V5"),  # missing field
        lambda t: t.update(Amount=-10),  # negative amount
        lambda t: t.update(V1="not a number"),  # wrong type
        lambda t: t.update(extra_field=1),  # unknown field
    ],
)
def test_invalid_input_returns_422(client, sample_transaction, mutate):
    tx = dict(sample_transaction)
    mutate(tx)
    assert client.post("/predict", json=tx).status_code == 422


def test_empty_batch_rejected(client):
    assert client.post("/predict/batch", json={"transactions": []}).status_code == 422


def test_service_degrades_without_model(client_without_model, sample_transaction):
    assert client_without_model.get("/health").json()["status"] == "degraded"
    r = client_without_model.post("/predict", json=sample_transaction)
    assert r.status_code == 503
