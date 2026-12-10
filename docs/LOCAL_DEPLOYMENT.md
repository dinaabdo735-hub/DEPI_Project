# Local Docker deployment

This guide runs the existing FastAPI API and Streamlit frontend on one Windows computer using Docker Desktop. It uses the exported XGBoost model in `exported_model/` and its saved decision threshold of `0.35`. No cloud service or Docker Compose is required.

Run the PowerShell commands from the repository root (the folder containing `Dockerfile` and `frontend/`). Start Docker Desktop and wait for its engine to be ready before running them.

## First run

Build the API image and start the API container:

```powershell
docker build -t credit-risk-api .
docker run -d --name credit-risk-api -p 127.0.0.1:8000:8000 credit-risk-api
```

Check that the API is healthy. The first request may take a few seconds while the model loads:

```powershell
docker ps --filter "name=credit-risk-api"
Invoke-RestMethod http://127.0.0.1:8000/health
```

The health response should contain `"status": "healthy"`, `"model_loaded": true`, and `"threshold": 0.35`. Open <http://127.0.0.1:8000/docs> for the interactive API documentation.

Start the frontend in a second Docker container. This mounts the existing `frontend/` folder read-only, including its dashboard data. The frontend installs the packages in `frontend/requirements.txt` inside its container on first start; it does not install Python on Windows.

```powershell
$frontendPath = (Resolve-Path .\frontend).Path
docker run -d --name credit-risk-frontend -p 127.0.0.1:8501:8501 -e API_URL=http://host.docker.internal:8000 --mount "type=bind,source=$frontendPath,target=/app,readonly" -w /app python:3.13-slim sh -c 'pip install -r requirements.txt && streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true'
```

Open <http://127.0.0.1:8501>. The sidebar should show **API online**, and the Predict tab should display a result with a **35% decision threshold**. The Data dashboard and Model performance tabs use files already in `frontend/data/`. `host.docker.internal` lets the frontend container reach the API through the computer's local port.

## Test a prediction

Send the included sample request from the repository root:

```powershell
$sample = Get-Content -Raw .\sample_input.json
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body $sample
```

The response should include `default_probability` between 0 and 1, `threshold` equal to `0.35`, and a `decision` of 0 or 1 with the matching `risk_classification`. To test the browser flow, open <http://127.0.0.1:8000/docs>, expand `POST /predict`, select **Try it out**, paste `sample_input.json`, and select **Execute**. An invalid `loan_grade` such as `Z` should return HTTP 422.

## Local deployment evidence

These screenshots were captured from the local Docker deployment on December 10, 2026. They use example inputs, so a prediction probability can differ from the `sample_input.json` response above.

| Evidence | Screenshot |
|---|---|
| Both containers running on ports 8000 and 8501 | [Docker Desktop containers](deployment_screenshots/01_containers_running.png) |
| Model loaded with threshold 0.35 | [Health response](deployment_screenshots/02_health_threshold_035.png) |
| `POST /predict` returned HTTP 200 and a low-risk decision | [Prediction response](deployment_screenshots/03_prediction_http_200.png) |
| Streamlit showed a low-risk prediction | [Low-risk result](deployment_screenshots/04_streamlit_low_risk.png) |
| Streamlit showed a high-risk prediction | [High-risk result](deployment_screenshots/05_streamlit_high_risk.png) |
| Frontend data dashboard | [Data dashboard](deployment_screenshots/06_data_dashboard.png) |
| XGBoost performance and 13 selected features | [Model performance](deployment_screenshots/07_model_performance.png) |

## Stop and restart after shutting down the laptop

Stop the frontend, then the API:

```powershell
docker stop credit-risk-frontend credit-risk-api
```

After starting the laptop again, open Docker Desktop and wait for its engine. Then restart the saved containers in this order:

```powershell
docker start credit-risk-api
docker start credit-risk-frontend
docker ps --filter "name=credit-risk"
```

Wait until the API shows **healthy**. The frontend may need a short time to run its startup command. Open <http://127.0.0.1:8000/health> and <http://127.0.0.1:8501> to check both services. `docker start` reuses the existing containers; it does not rebuild the image. If either service does not start, inspect `docker logs credit-risk-api` or `docker logs credit-risk-frontend`.

## Scope

Both published ports bind to `127.0.0.1`, so this setup is accessible on the local computer. The deployment check confirms that the model loads and the endpoints and frontend work; it does not measure model accuracy or make a real lending decision. No credentials or cloud deployment are involved.
