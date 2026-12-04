# Task 4 API Test Report

## Automated checks

Executed with the available local FastAPI/Pydantic environment:

```text
3 passed
```

The automated tests cover:

1. A valid request returns the probability, configured threshold, binary decision, and risk classification.
2. A `loan_grade` outside A–G is rejected with HTTP 422.
3. An unexpected input field is rejected with HTTP 422.

## Test boundary

The endpoint tests use a mock prediction model. The supplied MLflow model artifact was preserved in the package, but a full artifact-loading/inference smoke test was not run in this environment because the matching MLflow dependency (`mlflow==3.17.0`) is not installed here. Run `pip install -r requirements.txt`, then start the API and test `/health` and `/predict` on the target machine to verify the actual artifact in its pinned environment.
