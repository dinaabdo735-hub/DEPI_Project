# Credit Risk Prediction: an end-to-end MLOps project (DEPI)

Predicts whether a loan applicant is likely to default. The project covers data and modeling, experiment tracking
and model registry (MLflow), a prediction API (FastAPI), and containerization with CI (Docker, GitHub Actions).

## Result
| | |
|---|---|
| Model | Gradient Boosting (HistGradientBoostingClassifier, class_weight=balanced) |
| Decision threshold | 0.47 (default risk if probability >= 0.47) |
| Test precision / recall | about 0.81 / 0.80 |
| CV ROC-AUC / PR-AUC | 0.944 / 0.899 |

The model was selected with an explicit rule: highest recall among the models with cross-validated precision >= 0.80.

![Recall vs precision](docs/images/mlflow_scatter_recall_precision.png)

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
├── notebooks/                  Data preparation, EDA and model development notebooks
├── mlflow_tracking/            MLflow training / registry / export scripts (Task 3)
├── docs/                       Report (PDF), screenshots, handoff notes and per-task READMEs
└── data/                       Put credit_risk_dataset.csv here (not needed for the API)
```

| Part | Where |
|---|---|
| Data & modeling | `notebooks/` |
| Experiment tracking & model registry | `mlflow_tracking/`, `docs/MLflow_Project_Report.pdf` |
| Prediction API | `main.py`, `tests/`, `docs/Task4_API_README.md` |
| Docker & CI/CD | `Dockerfile`, `.github/workflows/ci.yml`, `docs/Task5_Docker_README.md` |
| Deployment | not included yet |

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
{"default_probability": 0.119144, "threshold": 0.47, "decision": 0, "risk_classification": "LOW_RISK"}
```

## Run the API without Docker
Use Python 3.13 and the pinned requirements:
```bash
pip install -r requirements.txt
uvicorn main:app --host 127.0.0.1 --port 8000
```

## Retrain / re-register the model
See `mlflow_tracking/README.md`.

## Notes
- Do not change the library versions in `requirements.txt` without re-testing: the saved model was trained with scikit-learn 1.9.1 and may not load with other versions.
- `loan_grade` must be one of A to G; other values are rejected with HTTP 422.
