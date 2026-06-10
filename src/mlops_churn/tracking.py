from __future__ import annotations

import json
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any


class ExperimentTracker(AbstractContextManager["ExperimentTracker"]):
    def __init__(
        self,
        experiment_name: str,
        run_name: str,
        fallback_dir: str | Path = "mlruns-lite",
    ) -> None:
        self.experiment_name = experiment_name
        self.run_name = run_name
        self.fallback_dir = Path(fallback_dir)
        self._mlflow: Any | None = None
        self._using_mlflow = False
        self._payload: dict[str, Any] = {
            "experiment_name": experiment_name,
            "run_name": run_name,
            "started_at": datetime.now(UTC).isoformat(),
            "params": {},
            "metrics": {},
            "artifacts": [],
        }

    def __enter__(self) -> ExperimentTracker:
        try:
            import mlflow  # type: ignore

            self._mlflow = mlflow
            mlflow.set_experiment(self.experiment_name)
            mlflow.start_run(run_name=self.run_name)
            self._using_mlflow = True
        except Exception as exc:  # pragma: no cover - depends on optional dependency
            self._payload["tracking_fallback_reason"] = str(exc)
        return self

    def log_params(self, params: dict[str, Any]) -> None:
        if self._using_mlflow:
            self._mlflow.log_params(params)
        self._payload["params"].update(params)

    def log_metrics(self, metrics: dict[str, float]) -> None:
        clean_metrics = {key: float(value) for key, value in metrics.items()}
        if self._using_mlflow:
            self._mlflow.log_metrics(clean_metrics)
        self._payload["metrics"].update(clean_metrics)

    def log_artifact(self, path: str | Path) -> None:
        artifact_path = Path(path)
        if self._using_mlflow:
            self._mlflow.log_artifact(str(artifact_path))
        self._payload["artifacts"].append(str(artifact_path))

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        self._payload["finished_at"] = datetime.now(UTC).isoformat()
        self._payload["status"] = "failed" if exc_type else "finished"

        if self._using_mlflow:
            self._mlflow.end_run(status="FAILED" if exc_type else "FINISHED")
        else:
            self.fallback_dir.mkdir(parents=True, exist_ok=True)
            with (self.fallback_dir / "runs.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(self._payload) + "\n")
        return None

