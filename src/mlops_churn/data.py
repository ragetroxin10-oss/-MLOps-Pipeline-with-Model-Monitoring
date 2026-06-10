from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CONTRACT_TYPES = ("month_to_month", "one_year", "two_year")
REGIONS = ("north", "south", "east", "west")


def generate_churn_data(rows: int, seed: int = 42, drift: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tenure = rng.integers(1, 73, size=rows)
    contract_probs = (0.64, 0.24, 0.12) if drift else (0.48, 0.32, 0.20)
    contract_type = rng.choice(CONTRACT_TYPES, size=rows, p=contract_probs)
    region = rng.choice(REGIONS, size=rows, p=(0.22, 0.30, 0.25, 0.23))
    autopay = rng.binomial(1, 0.50 if drift else 0.62, size=rows)

    base_charge = rng.normal(69 if drift else 63, 17, size=rows)
    monthly_charges = np.clip(base_charge + (contract_type == "month_to_month") * 8, 20, 130)
    support_tickets = rng.poisson(2.2 if drift else 1.4, size=rows)
    late_payments = rng.poisson(0.9 if drift else 0.45, size=rows)
    data_usage_gb = np.clip(rng.gamma(3.0 if drift else 2.6, 7.5, size=rows), 0.5, 90)

    month_to_month = contract_type == "month_to_month"
    one_year = contract_type == "one_year"
    south = region == "south"
    west = region == "west"

    logits = (
        -1.25
        - 0.035 * tenure
        + 0.032 * (monthly_charges - 60)
        + 0.34 * support_tickets
        + 0.48 * late_payments
        - 0.72 * autopay
        + 0.72 * month_to_month
        - 0.38 * one_year
        + 0.12 * south
        + 0.08 * west
        + 0.012 * (data_usage_gb - 20)
    )
    if drift:
        logits += 0.28

    probabilities = 1 / (1 + np.exp(-logits))
    churned = rng.binomial(1, probabilities)

    return pd.DataFrame(
        {
            "tenure_months": tenure.astype(int),
            "monthly_charges": monthly_charges.round(2),
            "support_tickets": support_tickets.astype(int),
            "late_payments": late_payments.astype(int),
            "data_usage_gb": data_usage_gb.round(2),
            "contract_type": contract_type,
            "autopay": autopay.astype(bool),
            "region": region,
            "churned": churned.astype(int),
        }
    )


def write_dataset(output: str | Path, rows: int, seed: int = 42, drift: bool = False) -> Path:
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = generate_churn_data(rows=rows, seed=seed, drift=drift)
    data.to_csv(output_path, index=False)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic churn data.")
    parser.add_argument("--output", type=Path, default=Path("data/churn.csv"))
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drift", action="store_true", help="Generate a shifted production-like sample.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = write_dataset(args.output, rows=args.rows, seed=args.seed, drift=args.drift)
    print(f"Wrote {args.rows} rows to {path}")


if __name__ == "__main__":
    main()

