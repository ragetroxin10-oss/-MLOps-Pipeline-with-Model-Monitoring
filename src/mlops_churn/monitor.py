from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_churn.config import DEFAULT_CONFIG_PATH, load_config
from mlops_churn.model import FEATURE_COLUMNS


def population_stability_index(
    reference: pd.Series,
    current: pd.Series,
    bins: int = 10,
) -> float:
    reference_numeric = pd.to_numeric(reference, errors="coerce").dropna().astype(float)
    current_numeric = pd.to_numeric(current, errors="coerce").dropna().astype(float)
    if reference_numeric.empty or current_numeric.empty:
        return 0.0

    quantiles = np.linspace(0, 1, bins + 1)
    breakpoints = np.unique(np.quantile(reference_numeric, quantiles))
    if len(breakpoints) < 3:
        breakpoints = np.linspace(reference_numeric.min(), reference_numeric.max() + 1e-6, bins + 1)

    reference_counts, _ = np.histogram(reference_numeric, bins=breakpoints)
    current_counts, _ = np.histogram(current_numeric, bins=breakpoints)

    reference_pct = np.clip(reference_counts / max(reference_counts.sum(), 1), 1e-6, None)
    current_pct = np.clip(current_counts / max(current_counts.sum(), 1), 1e-6, None)
    return float(((current_pct - reference_pct) * np.log(current_pct / reference_pct)).sum())


def categorical_drift_score(reference: pd.Series, current: pd.Series) -> float:
    reference_dist = reference.astype(str).value_counts(normalize=True)
    current_dist = current.astype(str).value_counts(normalize=True)
    categories = sorted(set(reference_dist.index) | set(current_dist.index))
    return float(
        sum(abs(float(current_dist.get(category, 0)) - float(reference_dist.get(category, 0))) for category in categories)
        / 2
    )


def run_evidently_report(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    output_dir: Path,
) -> str | None:
    try:
        from evidently.metric_preset import DataDriftPreset  # type: ignore
        from evidently.report import Report  # type: ignore

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference_data, current_data=current_data)
        output_path = output_dir / "evidently_report.html"
        report.save_html(str(output_path))
        return str(output_path)
    except Exception:
        return None


def run_drift_check(
    reference_path: str | Path,
    current_path: str | Path,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> Path:
    config = load_config(config_path)
    output_dir = config.monitoring_output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    reference = pd.read_csv(reference_path)
    current = pd.read_csv(current_path)
    psi_threshold = float(config.raw["monitoring"]["psi_threshold"])
    min_drifted_columns = int(config.raw["monitoring"]["min_drifted_columns"])

    column_reports: dict[str, dict[str, Any]] = {}
    for column in FEATURE_COLUMNS:
        if column not in reference.columns or column not in current.columns:
            continue

        if pd.api.types.is_numeric_dtype(reference[column]) or pd.api.types.is_bool_dtype(reference[column]):
            score = population_stability_index(reference[column], current[column])
            method = "psi"
            drifted = score >= psi_threshold
        else:
            score = categorical_drift_score(reference[column], current[column])
            method = "categorical_distribution_delta"
            drifted = score >= psi_threshold

        column_reports[column] = {
            "method": method,
            "score": round(score, 6),
            "threshold": psi_threshold,
            "drifted": drifted,
        }

    drifted_columns = [column for column, report in column_reports.items() if report["drifted"]]
    evidently_report = run_evidently_report(reference, current, output_dir)

    payload = {
        "checked_at": datetime.now(UTC).isoformat(),
        "reference_path": str(reference_path),
        "current_path": str(current_path),
        "rows": {"reference": len(reference), "current": len(current)},
        "drift_detected": len(drifted_columns) >= min_drifted_columns,
        "drifted_columns": drifted_columns,
        "min_drifted_columns": min_drifted_columns,
        "columns": column_reports,
        "evidently_report": evidently_report,
    }

    output_path = output_dir / "drift_report.json"
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run data drift monitoring.")
    parser.add_argument("--reference", type=Path, default=Path("models/production/reference_data.csv"))
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report_path = run_drift_check(args.reference, args.current, config_path=args.config)
    print(f"Wrote drift report to {report_path}")


if __name__ == "__main__":
    main()
