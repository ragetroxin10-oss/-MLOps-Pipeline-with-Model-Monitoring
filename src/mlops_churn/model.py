from __future__ import annotations

import hashlib
import json
import math
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

NUMERIC_COLUMNS = [
    "tenure_months",
    "monthly_charges",
    "support_tickets",
    "late_payments",
    "data_usage_gb",
]
BOOLEAN_COLUMNS = ["autopay"]
CATEGORICAL_COLUMNS = ["contract_type", "region"]
FEATURE_COLUMNS = NUMERIC_COLUMNS + BOOLEAN_COLUMNS + CATEGORICAL_COLUMNS


@dataclass
class FeatureEncoder:
    numeric_means: dict[str, float]
    numeric_stds: dict[str, float]
    categories: dict[str, list[str]]

    @classmethod
    def fit(cls, frame: pd.DataFrame) -> FeatureEncoder:
        numeric_means = {column: float(frame[column].mean()) for column in NUMERIC_COLUMNS}
        numeric_stds = {
            column: float(frame[column].std(ddof=0)) or 1.0 for column in NUMERIC_COLUMNS
        }
        categories = {
            column: sorted(str(value) for value in frame[column].dropna().unique())
            for column in CATEGORICAL_COLUMNS
        }
        return cls(numeric_means=numeric_means, numeric_stds=numeric_stds, categories=categories)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        missing_columns = [column for column in FEATURE_COLUMNS if column not in frame.columns]
        if missing_columns:
            raise ValueError(f"Missing feature columns: {', '.join(missing_columns)}")

        arrays: list[np.ndarray] = []
        for column in NUMERIC_COLUMNS:
            values = pd.to_numeric(frame[column], errors="coerce").fillna(self.numeric_means[column])
            scaled = (values.to_numpy(dtype=float) - self.numeric_means[column]) / self.numeric_stds[column]
            arrays.append(scaled.reshape(-1, 1))

        for column in BOOLEAN_COLUMNS:
            arrays.append(frame[column].astype(bool).astype(float).to_numpy().reshape(-1, 1))

        for column in CATEGORICAL_COLUMNS:
            values = frame[column].astype(str)
            for category in self.categories[column]:
                arrays.append((values == category).astype(float).to_numpy().reshape(-1, 1))

        return np.hstack(arrays)

    def feature_names(self) -> list[str]:
        names = list(NUMERIC_COLUMNS) + list(BOOLEAN_COLUMNS)
        for column in CATEGORICAL_COLUMNS:
            names.extend(f"{column}={category}" for category in self.categories[column])
        return names


@dataclass
class ChurnModel:
    weights: list[float]
    bias: float
    threshold: float
    encoder: FeatureEncoder
    metrics: dict[str, float]
    version: str
    created_at: str

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = self.encoder.transform(frame)
        logits = matrix @ np.asarray(self.weights, dtype=float) + self.bias
        return 1 / (1 + np.exp(-logits))

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(frame) >= self.threshold).astype(int)

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": self.weights,
            "bias": self.bias,
            "threshold": self.threshold,
            "encoder": asdict(self.encoder),
            "metrics": self.metrics,
            "version": self.version,
            "created_at": self.created_at,
            "feature_names": self.encoder.feature_names(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ChurnModel:
        encoder_payload = payload["encoder"]
        encoder = FeatureEncoder(
            numeric_means={key: float(value) for key, value in encoder_payload["numeric_means"].items()},
            numeric_stds={key: float(value) for key, value in encoder_payload["numeric_stds"].items()},
            categories={
                key: [str(item) for item in value]
                for key, value in encoder_payload["categories"].items()
            },
        )
        return cls(
            weights=[float(value) for value in payload["weights"]],
            bias=float(payload["bias"]),
            threshold=float(payload["threshold"]),
            encoder=encoder,
            metrics={key: float(value) for key, value in payload.get("metrics", {}).items()},
            version=str(payload["version"]),
            created_at=str(payload["created_at"]),
        )


def train_logistic_regression(
    x_train: np.ndarray,
    y_train: np.ndarray,
    learning_rate: float,
    epochs: int,
    l2_penalty: float,
) -> tuple[np.ndarray, float]:
    weights = np.zeros(x_train.shape[1], dtype=float)
    bias = 0.0

    for _ in range(epochs):
        logits = x_train @ weights + bias
        predictions = 1 / (1 + np.exp(-logits))
        error = predictions - y_train
        gradient_w = (x_train.T @ error) / len(y_train) + l2_penalty * weights
        gradient_b = float(error.mean())
        weights -= learning_rate * gradient_w
        bias -= learning_rate * gradient_b

    return weights, bias


def classification_metrics(
    y_true: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    y_pred = (probabilities >= threshold).astype(int)
    true_positive = int(((y_true == 1) & (y_pred == 1)).sum())
    true_negative = int(((y_true == 0) & (y_pred == 0)).sum())
    false_positive = int(((y_true == 0) & (y_pred == 1)).sum())
    false_negative = int(((y_true == 1) & (y_pred == 0)).sum())

    accuracy = (true_positive + true_negative) / max(len(y_true), 1)
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    return {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
    }


def roc_auc_score(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    positives = probabilities[y_true == 1]
    negatives = probabilities[y_true == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return 0.5

    sorted_scores = np.argsort(np.argsort(np.concatenate([positives, negatives]))) + 1
    positive_ranks = sorted_scores[: len(positives)]
    auc = (positive_ranks.sum() - len(positives) * (len(positives) + 1) / 2) / (
        len(positives) * len(negatives)
    )
    return float(auc)


def split_frame(
    frame: pd.DataFrame,
    target: str,
    validation_size: float,
    test_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if target not in frame.columns:
        raise ValueError(f"Target column '{target}' is missing.")

    shuffled = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    test_count = max(1, math.floor(len(shuffled) * test_size))
    validation_count = max(1, math.floor(len(shuffled) * validation_size))

    test = shuffled.iloc[:test_count].copy()
    validation = shuffled.iloc[test_count : test_count + validation_count].copy()
    train = shuffled.iloc[test_count + validation_count :].copy()
    if train.empty:
        raise ValueError("Training split is empty. Provide more rows or smaller split sizes.")
    return train, validation, test


def dataset_hash(frame: pd.DataFrame) -> str:
    csv_bytes = frame.sort_index(axis=1).to_csv(index=False).encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()[:12]


def save_model_artifact(
    model: ChurnModel,
    artifact_dir: str | Path,
    reference_data: pd.DataFrame,
    training_metrics: dict[str, float],
) -> Path:
    artifact_path = Path(artifact_dir)
    artifact_path.mkdir(parents=True, exist_ok=True)

    model_path = artifact_path / "model.json"
    metrics_path = artifact_path / "metrics.json"
    reference_path = artifact_path / "reference_data.csv"

    model_path.write_text(json.dumps(model.to_dict(), indent=2), encoding="utf-8")
    metrics_path.write_text(json.dumps(training_metrics, indent=2), encoding="utf-8")
    reference_data.to_csv(reference_path, index=False)
    return artifact_path


def load_model(path: str | Path) -> ChurnModel:
    model_path = Path(path)
    if model_path.is_dir():
        model_path = model_path / "model.json"
    payload = json.loads(model_path.read_text(encoding="utf-8"))
    return ChurnModel.from_dict(payload)


def promote_artifact(versioned_dir: str | Path, production_dir: str | Path) -> Path:
    source = Path(versioned_dir)
    destination = Path(production_dir)
    destination.mkdir(parents=True, exist_ok=True)

    for artifact_name in ("model.json", "metrics.json", "reference_data.csv"):
        shutil.copy2(source / artifact_name, destination / artifact_name)

    pointer = destination.parent / "production.json"
    pointer.write_text(
        json.dumps(
            {
                "active_model_dir": str(destination),
                "source_version_dir": str(source),
                "promoted_at": datetime.now(UTC).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return destination
