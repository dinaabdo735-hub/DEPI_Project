# Credit Risk Prediction: an end-to-end MLOps project (DEPI)

Predicts whether a loan applicant is likely to default. The project covers data and modeling, experiment tracking
and model registry (MLflow), a prediction API (FastAPI), and containerization with CI (Docker, GitHub Actions).

## Result
| | |
|---|---|
| Model | XGBoost (tuned, 13 features chosen by RFE, 4 engineered features) |
| Decision threshold | 0.35 (default risk if probability >= 0.35) |
| Test precision / recall | about 0.84 / 0.81 |
| CV ROC-AUC / PR-AUC | 0.947 / 0.903 |

The model was selected by the highest cross-validated PR-AUC among Random Forest, XGBoost and a Voting classifier. The threshold gives the highest recall while keeping precision at 0.80 or more.

## Repository structure
```
.
├── main.py, features.py        FastAPI service (Task 4); features.py holds the preprocessing code the saved model needs
├── exported_model/             The exported MLflow model + threshold.txt + versions.txt
├── requirements.txt            Pinned dependencies (they match the versions the model was trained with)
├── sample_input.json           Example request
├── tests/                      API tests (pytest)
├── Dockerfile, .dockerignore   Container image (Task 5)
├── .github/workflows/ci.yml    CI: tests, image build, container smoke test (Task 5)
├── notebooks/                  Data preparation, EDA and model development notebooks (credit_risk_model_final is the latest)
├── mlflow_tracking/            MLflow training / registry / export scripts (Task 3)
├── frontend/                   Streamlit web app: prediction, data dashboard, model performance
├── docs/                       Report (PDF), screenshots, handoff notes and per-task READMEs
└── data/                       Put credit_risk_dataset.csv here (not needed for the API)
```

| Part | Where |
|---|---|
| Data & modeling | `notebooks/` |
| Experiment tracking & model registry | `mlflow_tracking/`, `docs/MLflow_Project_Report.pdf` |
| Prediction API | `main.py`, `tests/`, `docs/Task4_API_README.md` |
| Docker & CI/CD | `Dockerfile`, `.github/workflows/ci.yml`, `docs/Task5_Docker_README.md` |
| Web app | `frontend/` |
| Local deployment | `docs/LOCAL_DEPLOYMENT.md` |

## Quick start: run the API with Docker
```bash
docker build -t credit-risk-api .
docker run --rm -p 8000:8000 credit-risk-api
```
- `http://127.0.0.1:8000/health` should show `"model_loaded": true`
- `http://127.0.0.1:8000/docs` is the Swagger UI for `POST /predict`

Example:
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary @sample_input.json
```
Response:
```json
{"default_probability": <0 to 1>, "threshold": 0.35, "decision": <0 or 1>, "risk_classification": "LOW_RISK or HIGH_RISK"}
```

## Completed local deployment

The FastAPI API and Streamlit frontend have been run and tested locally with Docker Desktop. The exported XGBoost model loads with decision threshold `0.35`. See the [local deployment guide](docs/LOCAL_DEPLOYMENT.md) for the two-container setup, endpoint checks, and stop/restart commands. No cloud service is needed.

## Run the API without Docker
Use Python 3.13 and the pinned requirements:
```bash
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```

## Retrain / re-register the model
See `mlflow_tracking/README.md`.

## Notes
- Do not change the library versions in `requirements.txt` without re-testing: the saved model was trained with scikit-learn 1.9.1 and XGBoost 3.4.1 and may not load with other versions.
- `loan_grade` must be one of A to G; other values are rejected with HTTP 422.
