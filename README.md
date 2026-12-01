# Credit Card Fraud Detection with MLOps

[![CI](https://github.com/ArslonbekArapov/fraud-detection-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/ArslonbekArapov/fraud-detection-mlops/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

An end-to-end machine learning system that detects fraudulent credit card
transactions. It covers the full lifecycle: data download and validation,
training and comparing five models on **highly imbalanced data**, experiment
tracking with **MLflow**, a **FastAPI** prediction service, a **Docker** image,
**pytest** tests and a **GitHub Actions** CI pipeline.

Only 0.17% of transactions are fraud, so a model that always says "not fraud"
is 99.8% accurate and completely useless. This project shows how to handle
that problem properly: the right metrics, an honest time-based split, and a
decision threshold tuned on validation data.

## Results

All numbers below come from `reports/metrics.json`, produced by
`make train` on the full dataset. The test set is the **last 20% of
transactions in time** and was used exactly once, after model selection.

**Selected model: XGBoost** (highest validation PR-AUC).

| Test set (56,962 transactions, 75 frauds) | Value |
|---|---|
| PR-AUC (average precision) | **0.792** |
| ROC-AUC | 0.980 |
| Precision at chosen threshold (0.62) | **0.885** |
| Recall at chosen threshold | **0.720** |
| F1 | 0.794 |
| Frauds caught / missed | 54 / 21 |
| False alarms | 7 (about 1.2 per 10,000 transactions) |
| Share of fraud *amount* caught | 52.5% |

Model comparison on the validation set (57 frauds):

| Model | Imbalance strategy | PR-AUC | ROC-AUC | Precision | Recall | F1 | Train time |
|---|---|---|---|---|---|---|---|
| Logistic regression | `class_weight="balanced"` | 0.757 | 0.973 | 0.927 | 0.667 | 0.776 | 1.0 s |
| Logistic regression | SMOTE oversampling | 0.704 | 0.967 | 0.694 | 0.754 | 0.723 | 0.8 s |
| Random forest | `balanced_subsample` | 0.772 | 0.965 | 0.956 | 0.754 | 0.843 | 50.4 s |
| **XGBoost** | none | **0.783** | **0.986** | 0.955 | 0.737 | 0.832 | 3.0 s |
| XGBoost | `scale_pos_weight = sqrt(neg/pos)` | 0.780 | 0.985 | 0.956 | 0.754 | 0.843 | 2.9 s |

Serving latency (Docker container, single request, 500 sequential calls on a
4-core 2.1 GHz Xeon): **p50 10.3 ms, p95 14.0 ms, p99 19.3 ms**.

<p>
  <img src="reports/figures/pr_curve.png" width="48%" alt="Precision-recall curve">
  <img src="reports/figures/confusion_matrix.png" width="40%" alt="Confusion matrix">
</p>
<p>
  <img src="reports/figures/model_comparison.png" width="48%" alt="Model comparison">
  <img src="reports/figures/feature_importance.png" width="44%" alt="Feature importance">
</p>

### What the results mean (and their limits)

- **The top three models are statistically very close.** With only 57 fraud
  cases in validation, a PR-AUC difference of 0.01 is about one transaction
  ranked differently. A fair conclusion is "tree ensembles beat linear models
  here", not "XGBoost is clearly the best".
- **SMOTE did not help** the linear model on this data. Class weights were
  simpler and better. Oversampling is not automatically an improvement.
- **The test PR-AUC (0.79) is close to validation (0.78)**, which suggests the
  model is not overfit to the validation set.
- **Recall by count (72%) is higher than recall by amount (52%).** Some of the
  missed frauds are large transactions. A real system would add a
  cost-sensitive threshold or a separate rule for high amounts.
- The features `V1` to `V28` are anonymised PCA components provided by the
  dataset authors, so feature importance cannot be explained in business terms.

## Architecture

```mermaid
flowchart LR
    subgraph Training["Training pipeline (offline)"]
        A[Download CSV<br/>+ SHA-256 check] --> B[Validate schema<br/>types, labels, ranges]
        B --> C[Chronological split<br/>60% train / 20% val / 20% test]
        C --> D[Train 5 candidate<br/>pipelines]
        D --> E[Tune threshold<br/>max F1 on validation]
        E --> F[Select best by<br/>validation PR-AUC]
        F --> G[Evaluate once<br/>on test set]
        G --> H[(Model bundle<br/>fraud_model.joblib)]
        D -.->|params and metrics| M[(MLflow<br/>tracking + registry)]
        G -.->|test metrics, plots, model| M
    end

    subgraph Serving["Serving (online)"]
        H --> I[FastAPI app<br/>loads model at start-up]
        I --> J["/predict, /predict/batch<br/>/health, /model/info"]
    end

    U[Client] -- JSON transaction --> J
    J -- fraud_probability, is_fraud --> U

    subgraph CI["GitHub Actions"]
        K[ruff lint] --> L[pytest on<br/>synthetic data] --> N[docker build<br/>+ container smoke test]
    end
```

Each model is a scikit-learn `Pipeline`:
`FraudFeatures -> (StandardScaler) -> (SMOTE) -> classifier`. Because feature
engineering lives *inside* the pipeline, the API runs exactly the same
transformations as training. The saved bundle contains the pipeline, the tuned
threshold, the model name, the version and the test metrics.

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
by the Machine Learning Group of ULB (Université Libre de Bruxelles) and
Worldline: 284,807 European card transactions over two days in September 2013,
of which 492 (0.172%) are fraud. The project downloads a public mirror hosted
by TensorFlow and verifies its SHA-256 checksum. The dataset is licensed
[ODbL](https://opendatacommons.org/licenses/odbl/1-0/) and is not committed to
this repository.

| Column | Meaning |
|---|---|
| `Time` | Seconds since the first transaction in the dataset |
| `V1` ... `V28` | Anonymised PCA components of the original features |
| `Amount` | Transaction amount |
| `Class` | 1 = fraud, 0 = legitimate |

Engineered features: `log1p(Amount)` (amount is very skewed) and the hour of
day encoded as `sin`/`cos` (raw `Time` would not generalise to new days).

## Project structure

```
fraud-detection-mlops/
├── src/fraud_detection/
│   ├── config.py          # paths, column names, constants
│   ├── data.py            # download, checksum, validation, time split
│   ├── features.py        # FraudFeatures sklearn transformer
│   ├── models.py          # 5 candidate pipelines
│   ├── evaluate.py        # PR-AUC, threshold tuning, business metrics
│   ├── train.py           # training + MLflow + model selection (CLI)
│   ├── plots.py           # evaluation figures
│   ├── predict.py         # FraudModel: load bundle, validate, predict
│   └── api/
│       ├── main.py        # FastAPI app
│       └── schemas.py     # Pydantic request/response models
├── tests/                 # 34 pytest tests (synthetic data, no download)
├── reports/               # metrics.json + figures from the last training run
├── scripts/               # example request bodies (one legit, one fraud)
├── docs/                  # learning guide, interview questions, publishing
├── .github/workflows/ci.yml
├── Dockerfile, docker-compose.yml, Makefile
├── requirements.txt       # pinned serving dependencies
└── requirements-dev.txt   # + MLflow, matplotlib, pytest, ruff
```

## Installation

Requires Python 3.12 or 3.13 and about 1 GB of free disk space.

```bash
git clone https://github.com/ArslonbekArapov/fraud-detection-mlops.git
cd fraud-detection-mlops
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
make install                       # or: pip install -r requirements-dev.txt && pip install -e . --no-deps
```

No `make` on Windows? Run the Python commands shown in the `Makefile` directly.

## Usage

### 1. Train

```bash
make data      # downloads ~150 MB and checks the SHA-256
make train     # trains 5 models (~1-2 min on 4 CPU cores), logs to MLflow
```

This writes `models/fraud_model.joblib`, `reports/metrics.json` and
`reports/figures/*.png`, and registers a new version of `fraud-detector` in the
MLflow model registry.

Other options:

```bash
python -m fraud_detection.train --models xgboost random_forest   # subset
python -m fraud_detection.train --sample-frac 0.2 --no-mlflow    # quick run
```

### 2. Explore experiments in MLflow

```bash
make mlflow-ui     # open http://127.0.0.1:5000
```

Every candidate is one run with its hyper-parameters and validation metrics.
The `final-<model>` run holds test metrics, plots and the logged model.

### 3. Serve the API

```bash
make serve         # http://127.0.0.1:8000/docs for interactive Swagger docs
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d @scripts/sample_fraud.json
```

Real response (this is a fraud transaction from the test set):

```json
{
  "fraud_probability": 0.9931733012199402,
  "is_fraud": true,
  "threshold": 0.6223304867744446,
  "model_name": "xgboost",
  "model_version": "1.0.0"
}
```

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | `ok` if the model is loaded, `degraded` otherwise |
| `/model/info` | GET | Model name, version, threshold, training date, test metrics |
| `/predict` | POST | Score one transaction |
| `/predict/batch` | POST | Score up to 1,000 transactions |

Invalid input (missing field, wrong type, negative amount, unknown field)
returns **422** with a clear message. If no model is loaded the service still
starts, reports `degraded` and returns **503** for predictions.

### 4. Run with Docker

```bash
make train            # the image copies models/fraud_model.joblib
make docker-build
make docker-run       # http://127.0.0.1:8000/docs
# or, with the MLflow UI as well:
docker compose --profile mlflow up --build
```

The image runs as a non-root user, has a health check, and is about 700 MB
(the CPU-only XGBoost build saves about 200 MB of CUDA libraries).

### 5. Test and lint

```bash
make test     # 34 tests, about 10 seconds
make lint
```

Tests use synthetic data, so they run in CI without downloading the dataset.
They cover data validation, the time split, feature engineering, metrics,
training and model selection, MLflow logging, and every API endpoint
including error cases.

## Technologies

| Area | Tools | Why |
|---|---|---|
| Modelling | scikit-learn, XGBoost, imbalanced-learn | Strong, fast baselines for tabular data; SMOTE for comparison |
| Experiment tracking | MLflow (SQLite backend, model registry) | Compare runs, keep every model version reproducible |
| Serving | FastAPI, Pydantic, Uvicorn | Automatic validation and OpenAPI docs, async server |
| Packaging | Docker, `pyproject.toml`, pinned requirements | Same environment everywhere |
| Quality | pytest, ruff, GitHub Actions | Every push is linted, tested and built |

## Design decisions

- **Time-based split, not random.** A model is always trained on the past and
  used on the future. A random split leaks future patterns into training and
  gives optimistic scores.
- **PR-AUC as the main metric.** With 0.17% positives, ROC-AUC looks great for
  almost any model (all are above 0.96 here). PR-AUC shows real differences.
- **Threshold tuned on validation.** The default 0.5 is arbitrary. The
  threshold that maximises F1 on validation is stored in the model bundle and
  used by the API.
- **Test set used once.** Model selection and threshold tuning only see
  validation data, so the test score is an honest estimate.
- **Checksum on download.** Guarantees everyone trains on the same bytes.

## Possible improvements

- Cost-sensitive threshold (for example: a missed fraud costs its amount, a
  false alarm costs a fixed review fee).
- Hyper-parameter search with Optuna, logged to MLflow.
- Probability calibration (isotonic or Platt scaling).
- Data drift monitoring of incoming requests (for example with Evidently).
- SHAP values for per-prediction explanations.
- Deploy the container to a free tier (Render, Fly.io or Hugging Face Spaces).

## Learning material

- [docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md): how everything works, in plain English
- [docs/INTERVIEW_QUESTIONS.md](docs/INTERVIEW_QUESTIONS.md): interview questions and practice exercises

## License

Code: [MIT](LICENSE). Dataset: ODbL, by ULB Machine Learning Group and
Worldline (see *Dataset* above).

## Acknowledgements

Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi.
*Calibrating Probability with Undersampling for Unbalanced Classification.*
IEEE Symposium on Computational Intelligence and Data Mining (CIDM), 2015.
