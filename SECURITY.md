# Security Policy

## Runtime Surface

The API is designed for demo and portfolio deployments, but it should still be deployed like a real service.

- `/health` is intentionally unauthenticated for readiness and liveness probes.
- `/predict`, `/batch_predict`, `/metadata`, and `/metrics` require `X-API-Key`.
- `/docs`, `/redoc`, and `/openapi.json` are disabled by default.
- Model artifacts are loaded from local disk and are not accepted from user input.
- Prediction requests are validated with Pydantic bounds before inference.

## Required Deployment Secrets

Set `API_KEY` in the deployment environment. Do not commit real keys to this repository.

Optional development-only settings:

- `ENABLE_DOCS=true` exposes FastAPI docs. Keep this off in public environments.
- `MODEL_PATH` overrides the production model path.

## Reporting Issues

For portfolio use, open a GitHub issue with:

- affected endpoint or script
- reproduction steps
- expected impact
- suggested mitigation, if known

