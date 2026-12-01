# Learning Guide: How This Project Works

This guide explains the project step by step in simple English. Read it with
the code open next to it. Each section points to the file to look at.

---

## 1. The problem

A bank wants to stop fraudulent card payments. For every transaction we must
answer: **"Is this fraud?"** This is **binary classification** (two classes:
fraud = 1, legitimate = 0).

The hard part: fraud is **rare**. In our data only 492 of 284,807 transactions
(0.17%) are fraud. This is called **class imbalance**, and it changes almost
every decision in the project.

---

## 2. The data (`src/fraud_detection/data.py`)

### Download with a checksum

`download_dataset()` downloads the CSV and computes its **SHA-256 hash**. A
hash is a fingerprint of the file. If even one byte is different, the hash is
different. We compare it with the known value, so we know everyone trains on
exactly the same data. This is part of **reproducibility**.

### Validation

`validate()` checks the data *before* we use it:

- all required columns exist
- all values are numbers (no text, no missing values)
- `Amount` is not negative
- `Class` contains only 0 and 1

Why? Bad data gives a bad model **silently**. It is much better to fail early
with a clear error message. The API uses the same function.

### Time-based split

`time_split()` sorts by `Time` and cuts the data into:

| Part | Share | Used for |
|---|---|---|
| train | first 60% | fitting the models |
| validation | next 20% | choosing the model and the threshold |
| test | last 20% | the final, honest score (used once) |

**Why not a random split?** In real life the model is trained on *past*
transactions and used on *future* ones. A random split mixes past and future,
so the model may "see the future" during training. Scores look better than
they will be in production. This mistake is called **data leakage**.

---

## 3. Features (`src/fraud_detection/features.py`)

- `V1` to `V28` are already prepared by the dataset authors (they used PCA to
  hide private information). We use them as they are.
- `Amount` is very skewed (most payments are small, a few are huge). We use
  `log1p(Amount) = log(1 + Amount)` to make it more balanced.
- `Time` is "seconds since the first transaction". Second 100,000 means
  nothing for a new day. We keep only the **hour of day** and encode it as
  `sin` and `cos`. Why? On a clock, 23:00 and 00:00 are neighbours. As plain
  numbers 23 and 0 look far apart. On a circle (sin, cos) they are close.

`FraudFeatures` is a **scikit-learn transformer** (it has `fit` and
`transform`). We put it *inside* the model pipeline. So when the API receives
raw data, it runs exactly the same code as training. If you write feature code
twice (once for training, once for the API), the two copies will eventually
differ. This bug is called **training/serving skew**.

---

## 4. The models (`src/fraud_detection/models.py`)

We train five **pipelines**. A pipeline is a chain of steps that behaves like
one model: `pipeline.fit(X, y)` and `pipeline.predict_proba(X)`.

| Name | Model | How it handles imbalance |
|---|---|---|
| `logreg_balanced` | Logistic regression | `class_weight="balanced"`: mistakes on fraud cost more |
| `logreg_smote` | Logistic regression | SMOTE creates synthetic fraud examples |
| `random_forest` | Random forest | `class_weight="balanced_subsample"` |
| `xgboost` | XGBoost | nothing (baseline) |
| `xgboost_weighted` | XGBoost | `scale_pos_weight`: fraud examples get more weight |

### How the algorithms work (short version)

- **Logistic regression** computes a weighted sum of the features and passes
  it through the sigmoid function to get a probability between 0 and 1. It can
  only draw a straight boundary between the classes. It needs scaled features,
  which is why it has a `StandardScaler` step.
- **Random forest** trains hundreds of decision trees, each on a random
  sample of rows and features, and averages their votes. Averaging reduces
  overfitting.
- **XGBoost (gradient boosting)** also builds many trees, but *one after
  another*. Each new tree tries to fix the errors of all previous trees. It is
  usually the strongest algorithm for tabular data.

### Class weights vs SMOTE

- **Class weights** do not change the data. They make the loss function punish
  a missed fraud more than a false alarm.
- **SMOTE** (Synthetic Minority Over-sampling Technique) creates new fake
  fraud rows by drawing points between real fraud rows and their neighbours.
  Important: SMOTE must only run on **training** data. That is why we use
  `imblearn.pipeline.Pipeline`: it applies SMOTE during `fit()` and skips it
  during `predict()`.

In our results SMOTE was **worse** than class weights. Popular techniques do
not always help; you must measure.

---

## 5. Evaluation (`src/fraud_detection/evaluate.py`)

### Why accuracy is useless here

If a model always says "not fraud", it is right 99.83% of the time. Accuracy
99.83%, and it catches zero fraud.

### The metrics we use

From the **confusion matrix**:

|  | Predicted legit | Predicted fraud |
|---|---|---|
| **Actually legit** | TN (true negative) | FP (false alarm) |
| **Actually fraud** | FN (missed fraud) | TP (caught fraud) |

- **Precision** = TP / (TP + FP): "When we say fraud, how often are we right?"
- **Recall** = TP / (TP + FN): "Of all fraud, how much do we catch?"
- **F1** = the harmonic mean of precision and recall.
- **PR-AUC** (average precision): the area under the precision-recall curve.
  It measures quality over *all* thresholds. A random model scores about
  0.0013 here (the fraud rate); a perfect model scores 1.0.
- **ROC-AUC**: also threshold-free, but it looks good even for weak models
  when the data is very imbalanced (all our models are above 0.96). That is
  why we choose models by PR-AUC.

### Choosing the threshold

A model outputs a probability, for example 0.73. We need a rule: "fraud if
probability ≥ threshold". 0.5 is not special. `best_f1_threshold()` tries all
thresholds on the **validation** set and picks the one with the best F1.
For our XGBoost model this is 0.62. We save it in the model bundle so the API
uses the same value.

In a real bank the threshold is a **business decision**: a missed fraud costs
money, and a false alarm costs a support call and an annoyed customer.

---

## 6. Training and MLflow (`src/fraud_detection/train.py`)

The `train()` function:

1. splits the data by time
2. trains each candidate on train
3. scores validation, tunes the threshold, logs everything to MLflow
4. picks the best model by validation PR-AUC
5. evaluates it **once** on test
6. saves the bundle with `joblib`, plus `reports/metrics.json` and plots
7. logs the final model to MLflow and registers it as `fraud-detector`

### What MLflow gives you

Without MLflow, after 20 experiments you forget which settings produced which
score. MLflow stores, for each **run**: parameters, metrics, files
(artifacts) and the model. The **model registry** gives each saved model a
version number (v1, v2, ...). Open `make mlflow-ui` and compare runs in the
browser.

We use a SQLite file (`mlflow.db`) as the backend. It is free and needs no
server.

---

## 7. The API (`src/fraud_detection/api/`)

**FastAPI** turns Python functions into web endpoints.

- `schemas.py` defines **Pydantic** models. Pydantic checks every request
  automatically: types, required fields, `Amount >= 0`, and
  `extra="forbid"` rejects unknown fields. Invalid requests get HTTP 422.
- `main.py`:
  - `lifespan` loads the model **once** when the server starts (loading on
    every request would be very slow).
  - If the model file is missing, the server still starts, `/health` says
    `degraded`, and predictions return HTTP 503 ("service unavailable").
  - A middleware logs every request with its duration and adds the
    `X-Process-Time-ms` header.

Open http://127.0.0.1:8000/docs to try the API in your browser.

---

## 8. Docker (`Dockerfile`)

Docker packages the code, Python and all libraries into one **image**. It
runs the same on any computer or cloud.

Good practices used:

- `python:3.13-slim` base image (small)
- `requirements.txt` is copied and installed **before** the code, so Docker
  can cache that slow layer
- pinned versions, because a model saved with one scikit-learn version may
  not load with another
- `xgboost-cpu` instead of `xgboost`: removes about 200 MB of GPU libraries
  we do not use
- runs as a non-root user (security)
- `HEALTHCHECK` so Docker knows if the service is alive

---

## 9. Tests and CI (`tests/`, `.github/workflows/ci.yml`)

Tests use small **synthetic** data (`tests/conftest.py`), so they run in about
10 seconds and do not need the 150 MB download. We make fraud "learnable" in
the synthetic data by shifting V12, V14 and V17, similar to the real data.

What is tested: data validation errors, the time split, features, metrics,
training, model selection, MLflow logging, all API endpoints and error codes.

**GitHub Actions** runs on every push:

1. `ruff` checks code style and common bugs
2. `pytest` on Python 3.12 and 3.13
3. trains a quick model, builds the Docker image and sends a real request to
   the running container

---

## 10. How to improve it (good exercises)

1. Replace the F1 threshold with a **cost-based** one.
2. Add **Optuna** hyper-parameter search and log each trial to MLflow.
3. Add **SHAP** explanations to the `/predict` response.
4. Add **drift monitoring**: compare the distribution of incoming requests
   with the training data.
5. Deploy the Docker image to a free host and add the live link to the README.
