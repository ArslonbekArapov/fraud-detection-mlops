# ---- Fraud Detection API image ----
# Small Python base image; the model is trained outside Docker (`make train`)
# and copied in, so the image only contains what is needed for serving.
ARG BASE_IMAGE=python:3.13-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FRAUD_MODEL_PATH=/app/models/fraud_model.joblib

# Note: no apt packages needed. Recent XGBoost wheels bundle their own OpenMP library.

WORKDIR /app

# Install dependencies first: this layer is cached until requirements change
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

COPY models/fraud_model.joblib ./models/fraud_model.joblib

# Never run as root inside a container
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "fraud_detection.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
