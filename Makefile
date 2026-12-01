.PHONY: install data train train-fast test lint format serve mlflow-ui docker-build docker-run

PY ?= python

install:          ## install package + training/dev tools
	$(PY) -m pip install -r requirements-dev.txt
	$(PY) -m pip install -e . --no-deps  # deps come from the pinned files above

data:             ## download the dataset (~150 MB) and verify its checksum
	$(PY) -m fraud_detection.data

train: data       ## train all candidates, log to MLflow, save best model
	$(PY) -m fraud_detection.train

train-fast: data  ## train only XGBoost, without MLflow
	$(PY) -m fraud_detection.train --models xgboost --no-mlflow

test:
	$(PY) -m pytest

lint:
	ruff check . && ruff format --check .

format:
	ruff check --fix . && ruff format .

serve:
	uvicorn fraud_detection.api.main:app --reload --port 8000

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

docker-build:
	docker build -t fraud-detection-api:latest .

docker-run:
	docker run --rm -p 8000:8000 fraud-detection-api:latest
