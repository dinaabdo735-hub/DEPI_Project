# Task 4 — Credit Risk Prediction API

## Purpose

This FastAPI service exposes the model handed over by Task 3 through `POST /predict`. It loads the exported MLflow model, accepts one raw applicant record, and returns the default probability and the decision made with the saved threshold.

## Model handoff used

- Registered model metadata: `credit-risk-model`, version `1`
- Model artifact: `exported_model/`
- Model algorithm: Gradient Boosting (as documented in the Task 3 handoff)
- Threshold: read from `exported_model/threshold.txt` (handoff value `0.47`)
- Input: the 11 raw features specified in `DENAHANDOFF.md`
- Preprocessing: already included in the saved model pipeline; do not preprocess the API input a second time

The exported model is kept unchanged. `features.py` is next to `main.py` because the saved MLflow model references `features.mark_invalid_as_nan`.

## Project structure

```text
Task4_Prediction_API/
├── main.py
├── features.py
├── requirements.txt
├── sample_input.json
├── README.md
├── exported_model/
│   ├── MLmodel
│   ├── model.skops
│   ├── threshold.txt
│   ├── versions.txt
│   └── ...
└── tests/
    └── test_api.py
```

## Setup

Use Python 3.13.6, matching the model handoff. From this folder run:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install the pinned dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the API

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

Open the interactive Swagger documentation at `http://127.0.0.1:8000/docs`.

Other endpoints:

- `GET /` — service welcome message
- `GET /health` — checks whether the model and threshold can load
- `POST /predict` — predicts default probability and risk decision

## Test the endpoint

With the server running, send `sample_input.json` to `POST http://127.0.0.1:8000/predict` using Swagger UI, Postman, or curl:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  --data-binary @sample_input.json
```

The response contains:

```json
{
  "default_probability": 0.123456,
  "threshold": 0.47,
  "decision": 0,
  "risk_classification": "LOW_RISK"
}
```

The probability shown above is an illustrative response shape, not a measured prediction for the sample applicant.

Decision rule from the Task 3 handoff:

- `decision = 1` when `default_probability >= threshold` (high risk)
- `decision = 0` otherwise (low risk)

## Input validation

Pydantic validates the 11 fields and rejects unknown extra fields. In particular, `loan_grade` must be one of `A` through `G`. Invalid request bodies return HTTP `422` before model inference. `person_emp_length` and `loan_int_rate` accept `null` because the handoff allows missing values.

## Automated tests

```bash
pytest -q
```

The tests mock the model to verify the endpoint response and input validation without changing or retraining the handed-over model. After installing the exact dependencies, also run the team's original `predict_example.py` logic against `exported_model` as a model-loading smoke test if needed.

## Error handling

- `422` — invalid input schema or field values
- `503` — model artifacts cannot be loaded by the health check
- `500` — unexpected prediction-time failure

## Scope boundary

This package implements Task 4 (Prediction API). Docker containerization and GitHub Actions CI/CD belong to Task 5, while cloud hosting and end-to-end deployment belong to Task 6.
## Deployment and Integration

The Credit Risk Prediction API has been successfully deployed locally using Docker and FastAPI.

### Deployment Results

- Docker image built successfully.
- Container is running and healthy.
- ML model loaded successfully.
- Low-risk and high-risk predictions verified.
- Invalid input validation verified.
- GitHub Actions CI pipeline passed.
- Automated unit tests and Docker smoke tests passed.

### Documentation

- [Deployment Guide](DEPLOYMENT.md)
- [Deployment Report](Deployment_Report.pdf)
- [Deployment Evidence](deployment_evidence/deployment_evidence/)

### Local API

- Swagger UI: http://localhost:8000/docs
- Health Check: http://localhost:8000/health
- Prediction Endpoint: POST /predict

Deployment Environment: Local Docker.
