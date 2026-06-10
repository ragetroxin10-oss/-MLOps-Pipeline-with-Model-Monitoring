# End-to-End MLOps Pipeline with Model Monitoring

This project is a portfolio-grade MLOps system for a customer churn classifier. The model is deliberately simple; the engineering surface is the point: reproducible training, experiment tracking, artifact versioning, FastAPI serving, Docker packaging, CI checks, drift monitoring, and retraining hooks.

## What Is Included

- Synthetic churn data generation for offline, repeatable demos.
- Automated training with metrics, model artifact promotion, and a local model registry.
- MLflow experiment tracking when `mlflow` is installed, with a JSONL fallback for constrained environments.
- FastAPI REST serving with health, metadata, single prediction, batch prediction, and Prometheus metrics endpoints.
- Drift monitoring with Evidently AI when installed, plus a built-in PSI-based detector.
- Retraining trigger script that can run after drift alerts.
- Dockerfile and GitHub Actions CI workflow.

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Generate data and train a production model:

```powershell
python -m mlops_churn.data --output data/churn.csv --rows 5000
python -m mlops_churn.train --data data/churn.csv --promote
```

Start the API:

```powershell
$env:API_KEY = "change-me-local-demo-key"
uvicorn mlops_churn.api:app --host 0.0.0.0 --port 8000
```

Try a prediction:

```powershell
Invoke-RestMethod `
  -Uri http://localhost:8000/predict `
  -Method Post `
  -Headers @{ "X-API-Key" = "change-me-local-demo-key" } `
  -ContentType application/json `
  -Body '{
    "tenure_months": 9,
    "monthly_charges": 92.5,
    "support_tickets": 4,
    "late_payments": 2,
    "data_usage_gb": 38.5,
    "contract_type": "month_to_month",
    "autopay": false,
    "region": "south"
  }'
```

Run drift monitoring:

```powershell
python -m mlops_churn.data --output data/current.csv --rows 2000 --drift
python -m mlops_churn.monitor --current data/current.csv --reference models/production/reference_data.csv
```

Trigger retraining if drift is detected:

```powershell
python -m mlops_churn.retrain --current data/current.csv --drift-report reports/drift/drift_report.json
```

## Docker

```powershell
docker build -t churn-mlops .
docker run --rm -p 8000:8000 -e API_KEY="change-me-local-demo-key" churn-mlops
```

## Security Defaults

- `/health` is open for readiness probes only.
- `/predict`, `/batch_predict`, `/metadata`, and `/metrics` require the `X-API-Key` header.
- FastAPI docs and OpenAPI JSON are disabled by default. Set `ENABLE_DOCS=true` only in trusted development environments.
- Do not commit `API_KEY` values. Provide them through deployment secrets or environment variables.

## Project Layout

```text
.
|-- .github/workflows/ci.yml
|-- configs/pipeline.yaml
|-- deploy/azureml/
|-- src/mlops_churn/
|-- tests/
|-- Dockerfile
|-- pyproject.toml
`-- requirements.txt
```

## MLOps Flow

1. `mlops_churn.data` generates deterministic reference, training, and drifted datasets.
2. `mlops_churn.train` trains a churn classifier, logs metrics, writes a versioned artifact, and promotes it to `models/production`.
3. `mlops_churn.api` loads the promoted model and exposes REST endpoints.
4. `mlops_churn.monitor` compares production/reference data to current data and emits drift reports.
5. `mlops_churn.retrain` can retrain and promote a new model when drift crosses the configured threshold.
6. GitHub Actions runs linting, tests, a training smoke test, and a Docker build check.

## Optional Cloud Deployment

The `deploy/azureml` folder contains starter Azure ML command and endpoint specs. They are intentionally thin because credentials, subscription IDs, registries, and compute names are environment-specific.
