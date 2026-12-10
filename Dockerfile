# Credit Risk Prediction API
# Python version matches the one the model was trained with (3.13.x, see exported_model/versions.txt).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    GIT_PYTHON_REFRESH=quiet \
    PORT=8000

WORKDIR /app

# XGBoost needs the OpenMP runtime, which the slim image does not include
RUN apt-get -o Acquire::Retries=5 \
    -o Acquire::http::Timeout=120 update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies first so Docker can cache this layer
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Application code and the exported model
COPY main.py features.py ./
COPY exported_model ./exported_model

# Run as a non-root user
RUN useradd --create-home --uid 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# The model is loaded on the first /health call, so allow some start-up time
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
  CMD python -c "import os,urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=8)" || exit 1

# 0.0.0.0 so the API is reachable from outside the container; PORT can be overridden by the host platform
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
