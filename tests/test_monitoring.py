from __future__ import annotations

import json
from pathlib import Path

from mlops_churn.data import write_dataset
from mlops_churn.monitor import run_drift_check


def test_monitoring_detects_shifted_data(tmp_path: Path) -> None:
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
  epochs: 100
  l2_penalty: 0.001
  validation_size: 0.2
  test_size: 0.2
  decision_threshold: 0.5
registry:
  root: {(tmp_path / "registry").as_posix()}
  production_dir: {(tmp_path / "production").as_posix()}
monitoring:
  output_dir: {(tmp_path / "reports").as_posix()}
  psi_threshold: 0.1
  min_drifted_columns: 1
""",
        encoding="utf-8",
    )
    reference = write_dataset(tmp_path / "reference.csv", rows=1000, seed=1)
    current = write_dataset(tmp_path / "current.csv", rows=1000, seed=1, drift=True)

    report_path = run_drift_check(reference, current, config_path=config_path)

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["drift_detected"] is True
    assert payload["drifted_columns"]

