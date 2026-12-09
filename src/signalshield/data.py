"""Generate deterministic, clearly synthetic transaction data for the demo."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "amount",
    "account_age_days",
    "transactions_1h",
    "devices_30d",
    "merchant_risk",
    "is_international",
    "is_new_device",
    "distance_from_last_km",
    "chargebacks_90d",
    "known_compromised_device",
    "event_hour",
]


def make_dataset(rows: int = 40_000, seed: int = 2026) -> pd.DataFrame:
    """Create a time-ordered synthetic dataset with a modest prevalence and drift."""
    if rows < 2_000:
        raise ValueError("Use at least 2,000 rows for chronological train/validation/test splits.")
    rng = np.random.default_rng(seed)
    seconds = rng.integers(0, 180 * 24 * 60 * 60, size=rows)
    event_time = pd.Timestamp("2025-01-01", tz="UTC") + pd.to_timedelta(seconds, unit="s")
    order = np.argsort(seconds)
    event_time = event_time[order]
    days = seconds[order] / 86_400

    amount = np.clip(rng.lognormal(3.1, 1.0, rows), 1, 12_000)[order]
    account_age = np.clip(rng.lognormal(4.0, 1.25, rows), 0, 3_650)[order]
    transactions_1h = np.clip(rng.poisson(1.25, rows), 0, 15)[order]
    devices_30d = np.clip(rng.poisson(1.15, rows) + 1, 1, 12)[order]
    merchant_risk = rng.beta(2.0, 5.0, rows)[order]
    international = rng.binomial(1, 0.075, rows)[order]
    new_device = rng.binomial(1, 0.13, rows)[order]
    distance = np.clip(rng.exponential(70, rows), 0, 2_000)[order]
    chargebacks = np.clip(rng.poisson(0.045, rows), 0, 5)[order]
    compromised = rng.binomial(1, 0.006, rows)[order]
    hour = pd.DatetimeIndex(event_time).hour.to_numpy()

    # A distribution shift after day 120 makes out-of-time monitoring meaningful.
    drift = (days >= 120).astype(float) * 0.45
    logit = (
        -5.1
        + 0.62 * np.log1p(amount / 40)
        + 1.05 * (account_age < 14)
        + 0.28 * transactions_1h
        + 0.38 * (devices_30d >= 3)
        + 1.25 * merchant_risk
        + 0.95 * international
        + 1.0 * new_device
        + 0.0007 * distance
        + 1.15 * chargebacks
        + 3.0 * compromised
        + 1.1 * (international * new_device)
        + 0.22 * np.isin(hour, [0, 1, 2, 3, 4]).astype(float)
        + drift
    )
    probability = 1 / (1 + np.exp(-logit))
    fraud = rng.binomial(1, probability, rows)[order]

    frame = pd.DataFrame(
        {
            "transaction_id": [f"syn_{i:07d}" for i in range(rows)],
            "event_time": event_time.astype(str),
            "amount": amount,
            "account_age_days": account_age,
            "transactions_1h": transactions_1h,
            "devices_30d": devices_30d,
            "merchant_risk": merchant_risk,
            "is_international": international,
            "is_new_device": new_device,
            "distance_from_last_km": distance,
            "chargebacks_90d": chargebacks,
            "known_compromised_device": compromised,
            "event_hour": hour,
            "fraud_label": fraud.astype(int),
        }
    )
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=40_000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("data/synthetic_transactions.csv"))
    args = parser.parse_args()
    frame = make_dataset(args.rows, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(
        f"Wrote {len(frame):,} synthetic rows to {args.output}; "
        f"fraud prevalence={frame['fraud_label'].mean():.2%}"
    )


if __name__ == "__main__":
    main()
