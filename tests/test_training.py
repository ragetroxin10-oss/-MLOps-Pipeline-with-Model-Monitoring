from __future__ import annotations

import json
from pathlib import Path

from mlops_churn.data import write_dataset
from mlops_churn.model import load_model
from mlops_churn.train import train_pipeline


def test_training_writes_versioned_artifact(tmp_path: Path) -> None:
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        """
project:
  name: churn-mlops-test
  experiment_name: churn-classifier-test
data:
  target: churned
  reference_sample_rows: 100
  random_seed: 42
training:
  learning_rate: 0.08
  epochs: 300
  l2_penalty: 0.001
  validation_size: 0.2
  test_size: 0.2
  decision_threshold: 0.5
registry:
  root: PLACEHOLDER_REGISTRY
  production_dir: PLACEHOLDER_PRODUCTION
monitoring:
  output_dir: PLACEHOLDER_REPORTS
  psi_threshold: 0.2
  min_drifted_columns: 2
""".replace("PLACEHOLDER_REGISTRY", str(tmp_path / "registry").replace("\\", "/"))
        .replace("PLACEHOLDER_PRODUCTION", str(tmp_path / "production").replace("\\", "/"))
        .replace("PLACEHOLDER_REPORTS", str(tmp_path / "reports").replace("\\", "/")),
        encoding="utf-8",
    )
    data_path = write_dataset(tmp_path / "churn.csv", rows=800, seed=7)

    artifact_dir = train_pipeline(data_path, config_path=config_path, promote=True)

    assert (artifact_dir / "model.json").exists()
    assert (tmp_path / "production" / "model.json").exists()
    metrics = json.loads((artifact_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["accuracy"] >= 0.65

    model = load_model(tmp_path / "production")
    assert model.version
    assert model.metrics["roc_auc"] >= 0.65

