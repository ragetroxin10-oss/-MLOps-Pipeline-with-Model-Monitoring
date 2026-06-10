from __future__ import annotations

from pathlib import Path

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from mlops_churn import api
from mlops_churn.data import write_dataset
from mlops_churn.train import train_pipeline


def write_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        f"""
project:
  name: churn-mlops-test
  experiment_name: churn-classifier-test
data:
  target: churned
  reference_sample_rows: 100
  random_seed: 42
training:
  learning_rate: 0.08
  epochs: 250
  l2_penalty: 0.001
  validation_size: 0.2
  test_size: 0.2
  decision_threshold: 0.5
registry:
  root: {(tmp_path / "registry").as_posix()}
  production_dir: {(tmp_path / "production").as_posix()}
monitoring:
  output_dir: {(tmp_path / "reports").as_posix()}
  psi_threshold: 0.2
  min_drifted_columns: 2
""",
        encoding="utf-8",
    )
    return config_path


def test_api_predicts_with_promoted_model(tmp_path: Path, monkeypatch) -> None:
    data_path = write_dataset(tmp_path / "churn.csv", rows=700, seed=9)
    config_path = write_config(tmp_path)
    train_pipeline(data_path, config_path=config_path, promote=True)

    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "production" / "model.json")
    monkeypatch.setenv("API_KEY", "test-secret")
    api.get_model.cache_clear()
    client = TestClient(api.app)

    response = client.post(
        "/predict",
        headers={"X-API-Key": "test-secret"},
        json={
            "tenure_months": 8,
            "monthly_charges": 95.2,
            "support_tickets": 5,
            "late_payments": 2,
            "data_usage_gb": 44.0,
            "contract_type": "month_to_month",
            "autopay": False,
            "region": "south",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert 0 <= payload["churn_probability"] <= 1
    assert payload["churn_prediction"] in (0, 1)
    assert payload["model_version"]


def test_api_rejects_open_prediction_requests(tmp_path: Path, monkeypatch) -> None:
    data_path = write_dataset(tmp_path / "churn.csv", rows=700, seed=11)
    config_path = write_config(tmp_path)
    train_pipeline(data_path, config_path=config_path, promote=True)

    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "production" / "model.json")
    monkeypatch.setenv("API_KEY", "test-secret")
    api.get_model.cache_clear()
    client = TestClient(api.app)

    response = client.post(
        "/predict",
        json={
            "tenure_months": 8,
            "monthly_charges": 95.2,
            "support_tickets": 5,
            "late_payments": 2,
            "data_usage_gb": 44.0,
            "contract_type": "month_to_month",
            "autopay": False,
            "region": "south",
        },
    )

    assert response.status_code == 401


def test_api_rejects_unknown_categories(tmp_path: Path, monkeypatch) -> None:
    data_path = write_dataset(tmp_path / "churn.csv", rows=700, seed=13)
    config_path = write_config(tmp_path)
    train_pipeline(data_path, config_path=config_path, promote=True)

    monkeypatch.setattr(api, "MODEL_PATH", tmp_path / "production" / "model.json")
    monkeypatch.setenv("API_KEY", "test-secret")
    api.get_model.cache_clear()
    client = TestClient(api.app)

    response = client.post(
        "/predict",
        headers={"X-API-Key": "test-secret"},
        json={
            "tenure_months": 8,
            "monthly_charges": 95.2,
            "support_tickets": 5,
            "late_payments": 2,
            "data_usage_gb": 44.0,
            "contract_type": "free_trial",
            "autopay": False,
            "region": "south",
        },
    )

    assert response.status_code == 422


def test_public_docs_are_disabled_by_default() -> None:
    client = TestClient(api.app)

    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_non_health_routes_require_api_key_dependency() -> None:
    public_paths = {"/health"}
    protected_paths = {"/metadata", "/predict", "/batch_predict", "/metrics"}

    routes = {route.path: route for route in api.app.routes if isinstance(route, APIRoute)}
    assert protected_paths.issubset(routes)

    for path in protected_paths:
        dependencies = routes[path].dependant.dependencies
        assert any(dependency.call is api.require_api_key for dependency in dependencies)

    for path in public_paths:
        dependencies = routes[path].dependant.dependencies
        assert all(dependency.call is not api.require_api_key for dependency in dependencies)
