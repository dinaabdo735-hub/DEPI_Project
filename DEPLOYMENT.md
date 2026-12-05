# Local Deployment & Integration

## Credit Risk Prediction & MLOps Pipeline

### Deployment environment
The FastAPI prediction service and exported ML model were deployed locally using Docker Desktop on Windows with a Linux/WSL2 backend. Local deployment was selected to avoid paid cloud hosting and payment-card requirements.

### Build and run
From the repository root, with Docker Desktop running:

```bash
docker build -t credit-risk-api .
docker run -d --name credit-risk-container -p 127.0.0.1:8000:8000 credit-risk-api
docker ps
```

### API endpoints
- Health: http://localhost:8000/health
- Swagger UI: http://localhost:8000/docs
- Prediction: POST http://localhost:8000/predict

### Integration test results
Observed during local testing on December 5, 2026, using the running container and synthetic applicant records.

| Check | Observed result | Status |
|---|---|---|
| Docker image build | credit-risk-api:latest created | PASS |
| Container startup | Running, healthy | PASS |
| Health endpoint | status: healthy | PASS |
| Model loading | model_loaded: true | PASS |
| Low-risk prediction | HTTP 200; probability 0.085794; decision 0; LOW_RISK | PASS |
| High-risk prediction | HTTP 200; probability 0.997486; decision 1; HIGH_RISK | PASS |
| Invalid loan grade | HTTP 422; grade Z rejected | PASS |

The model classification threshold was 0.47. The two valid prediction requests returned classifications consistent with this threshold. The invalid request was rejected by input validation.

### Reproduce prediction tests
Open Swagger UI, expand POST /predict, select Try it out, paste the following synthetic JSON, and select Execute.

```json
{"person_age":30,"person_income":75000,"person_home_ownership":"RENT","person_emp_length":5,"loan_intent":"EDUCATION","loan_grade":"A","loan_amnt":10000,"loan_int_rate":7.5,"loan_percent_income":0.13,"cb_person_default_on_file":"N","cb_person_cred_hist_length":8}
```

High-risk test:

```json
{"person_age":23,"person_income":25000,"person_home_ownership":"RENT","person_emp_length":1,"loan_intent":"PERSONAL","loan_grade":"F","loan_amnt":15000,"loan_int_rate":18.5,"loan_percent_income":0.60,"cb_person_default_on_file":"Y","cb_person_cred_hist_length":3}
```

For the invalid-input test, change the first payload's loan_grade to Z; expect HTTP 422.

### Container management
```bash
docker logs credit-risk-container
docker stop credit-risk-container
docker start credit-risk-container
```

### Scope and limitations
The service is bound to localhost and is not publicly accessible. Cloud deployment, cloud secrets configuration, automatic cloud deployment, uptime and latency targets, and production security were not verified by these checks. No cloud credentials were required for the demonstrated local run. These functional checks do not establish model accuracy or suitability for real lending decisions.
