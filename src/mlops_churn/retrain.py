from __future__ import annotations

import argparse
import json
from pathlib import Path

from mlops_churn.config import DEFAULT_CONFIG_PATH
from mlops_churn.train import train_pipeline


def should_retrain(drift_report_path: str | Path) -> bool:
    payload = json.loads(Path(drift_report_path).read_text(encoding="utf-8"))
    return bool(payload.get("drift_detected", False))


def retrain_if_needed(
    current_data_path: str | Path,
    drift_report_path: str | Path,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    promote: bool = True,
) -> Path | None:
    if not should_retrain(drift_report_path):
        return None
    return train_pipeline(current_data_path, config_path=config_path, promote=promote)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retrain the model when drift is detected.")
    parser.add_argument("--current", type=Path, required=True, help="Current labeled data for retraining.")
    parser.add_argument("--drift-report", type=Path, default=Path("reports/drift/drift_report.json"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--no-promote", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = retrain_if_needed(
        current_data_path=args.current,
        drift_report_path=args.drift_report,
        config_path=args.config,
        promote=not args.no_promote,
    )
    if artifact is None:
        print("No retraining needed.")
    else:
        print(f"Retrained model artifact: {artifact}")


if __name__ == "__main__":
    main()

