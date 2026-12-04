# Task 5 - Docker & CI/CD

This adds a Docker image and a GitHub Actions pipeline for the Credit Risk Prediction API (Task 4). Nothing in `main.py`, `features.py` or `exported_model/` was changed.

## Files added
| File | Purpose |
|---|---|
| `Dockerfile` | Builds an image that runs the API with uvicorn on port 8000 |
| `.dockerignore` | Keeps tests, docs, caches and git files out of the image |
| `.github/workflows/ci.yml` | Runs the tests, builds the image and smoke-tests the container on every push / pull request |

## Run locally with Docker
Requires Docker Desktop (Windows/macOS) or Docker Engine (Linux). From the project root (the folder with `main.py`):

```bash
docker build -t credit-risk-api .
docker run --rm -p 8000:8000 --name credit-risk-api credit-risk-api
```

Then open:
- `http://127.0.0.1:8000/health` -> should show `"model_loaded": true` and `"threshold": 0.47`
- `http://127.0.0.1:8000/docs` -> Swagger UI to test `POST /predict`

Test from the terminal (Linux/macOS/Git Bash):
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary @sample_input.json
```

Stop the container with `Ctrl+C` (or `docker stop credit-risk-api` if you ran it with `-d`).

Optional: use another host port, e.g. `-p 9000:8000`, then browse to `http://127.0.0.1:9000`.

## What the CI pipeline does
1. **test job:** installs the pinned requirements on Python 3.13 and runs `pytest`.
2. **docker job** (only if tests pass): builds the image, starts the container and checks that
   - `/health` reports the model is loaded,
   - `/predict` returns a valid probability and decision for `sample_input.json`,
   - an invalid request is rejected with HTTP 422.

If any step fails, the commit/PR shows a red check and the container logs are printed in the job output.

## Notes
- The image uses Python 3.13 and the pinned versions in `requirements.txt`, because the model was trained with them (`exported_model/versions.txt`). Changing them can stop the model from loading.
- The server binds to `0.0.0.0` inside the container. The port comes from the `PORT` environment variable (default 8000), so hosting platforms that set their own port also work.
- The existing unit tests use a mock model. The CI smoke test is what exercises the real model.
- `requirements.txt` also contains `pytest` and `httpx`, so they are installed in the image too. This keeps the setup simple; they can be split into a separate dev requirements file later.

## Troubleshooting
- **Container exits immediately:** run `docker logs credit-risk-api`. A model-loading error usually means a different Python or library version.
- **Port already in use:** use another host port (`-p 9000:8000`).
- **Can't reach the API from the browser:** make sure you ran with `-p 8000:8000`.
