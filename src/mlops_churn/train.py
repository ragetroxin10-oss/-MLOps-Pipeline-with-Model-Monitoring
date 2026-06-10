from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from mlops_churn.config import DEFAULT_CONFIG_PATH, load_config
from mlops_churn.model import (
    ChurnModel,
    FeatureEncoder,
    classification_metrics,
    dataset_hash,
    promote_artifact,
    save_model_artifact,
    split_frame,
    train_logistic_regression,
)
from mlops_churn.tracking import ExperimentTracker


def train_pipeline(
    data_path: str | Path,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    promote: bool = False,
) -> Path:
    config = load_config(config_path)
    frame = pd.read_csv(data_path)
    training_config = config.raw["training"]

    train_frame, validation_frame, test_frame = split_frame(
        frame,
        target=config.target,
        validation_size=float(training_config["validation_size"]),
        test_size=float(training_config["test_size"]),
        seed=config.random_seed,
    )

    encoder = FeatureEncoder.fit(train_frame)
    x_train = encoder.transform(train_frame)
    y_train = train_frame[config.target].to_numpy(dtype=float)

    weights, bias = train_logistic_regression(
        x_train,
        y_train,
        learning_rate=float(training_config["learning_rate"]),
        epochs=int(training_config["epochs"]),
        l2_penalty=float(training_config["l2_penalty"]),
    )

    threshold = float(training_config["decision_threshold"])
    version = datetime.now(UTC).strftime("%Y%m%d%H%M%S") + "-" + dataset_hash(train_frame)
    draft_model = ChurnModel(
        weights=[float(value) for value in weights],
        bias=float(bias),
        threshold=threshold,
        encoder=encoder,
        metrics={},
        version=version,
        created_at=datetime.now(UTC).isoformat(),
    )

    validation_metrics = classification_metrics(
        validation_frame[config.target].to_numpy(dtype=int),
        draft_model.predict_proba(validation_frame),
        threshold=threshold,
    )
    test_metrics = {
        f"test_{key}": value
        for key, value in classification_metrics(
            test_frame[config.target].to_numpy(dtype=int),
            draft_model.predict_proba(test_frame),
            threshold=threshold,
        ).items()
    }
    metrics = validation_metrics | test_metrics
    model = ChurnModel(
        weights=draft_model.weights,
        bias=draft_model.bias,
        threshold=threshold,
        encoder=encoder,
        metrics=metrics,
        version=version,
        created_at=draft_model.created_at,
    )

    artifact_dir = config.registry_root / version
    reference_rows = int(config.raw["data"]["reference_sample_rows"])
    reference_data = train_frame.sample(
        n=min(reference_rows, len(train_frame)),
        random_state=config.random_seed,
    )

    save_model_artifact(
        model=model,
        artifact_dir=artifact_dir,
        reference_data=reference_data,
        training_metrics=metrics,
    )

    with ExperimentTracker(config.experiment_name, run_name=version) as tracker:
        tracker.log_params(
            {
                "rows": len(frame),
                "features": len(encoder.feature_names()),
                "learning_rate": float(training_config["learning_rate"]),
                "epochs": int(training_config["epochs"]),
                "l2_penalty": float(training_config["l2_penalty"]),
                "dataset_hash": dataset_hash(frame),
            }
        )
        tracker.log_metrics(metrics)
        tracker.log_artifact(artifact_dir / "model.json")
        tracker.log_artifact(artifact_dir / "metrics.json")

    if promote:
        promote_artifact(artifact_dir, config.production_dir)

    return artifact_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and version the churn model.")
    parser.add_argument("--data", type=Path, default=Path("data/churn.csv"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--promote", action="store_true", help="Promote artifact to production.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact_dir = train_pipeline(args.data, config_path=args.config, promote=args.promote)
    print(f"Wrote model artifact to {artifact_dir}")


if __name__ == "__main__":
    main()

