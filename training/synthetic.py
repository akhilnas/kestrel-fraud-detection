"""Synthetic FeatureRow Parquet generator (fixtures + local smoke train).

Phase 3 reads the Parquet rows produced by the Phase-2 streaming job. To unit
test and smoke-train without standing up Kafka + Spark + Redis, this module
emits a Parquet file with the exact ``FeatureRow.scala`` schema: monotonically
increasing ``event_ts`` (so the chronological split is meaningful), a realistic
~1% fraud rate, fraud rows skewed toward higher velocity/amount, and some null
``seconds_since_last_txn`` / ``last_lat`` / ``last_lng`` to exercise imputation.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

from .config import RANDOM_SEED


def _row(rng: random.Random, ts: datetime, *, is_fraud: bool, first_txn: bool) -> dict:
    """Build one FeatureRow-shaped record."""
    if is_fraud:
        cnt_1m = rng.randint(3, 15)
        amount = round(rng.uniform(200.0, 2000.0), 2)
    else:
        cnt_1m = rng.randint(0, 2)
        amount = round(abs(rng.gauss(60.0, 40.0)) + 1.0, 2)

    cnt_5m = cnt_1m + rng.randint(0, 5)
    cnt_1h = cnt_5m + rng.randint(0, 20)
    amounts_avg = round(amount * rng.uniform(0.6, 1.1), 2)

    return {
        "transaction_id": f"tx_{rng.getrandbits(64):016x}",
        "user_id": f"u_{rng.randint(0, 9999):06d}",
        "event_ts": ts,
        "hour_of_day": ts.hour,
        "amount": amount,
        "txn_count_1m": cnt_1m,
        "txn_count_5m": cnt_5m,
        "txn_count_1h": cnt_1h,
        "amount_sum_1h": round(amounts_avg * max(cnt_1h, 1), 2),
        "amount_avg_1h": amounts_avg,
        "amount_max_1h": round(amount * rng.uniform(1.0, 1.5), 2),
        "distinct_merchants_1h": rng.randint(1, max(1, cnt_1h)),
        "distinct_merchant_categories_1h": rng.randint(1, 10),
        "distinct_locations_1h": rng.randint(1, max(1, cnt_1h)),
        # First-ever transaction for a user has no prior event -> null, like the
        # streaming job emits. ~5% of rows simulate this cold-start case.
        "seconds_since_last_txn": None if first_txn else float(rng.randint(1, 7200)),
        "last_lat": None if first_txn else round(rng.uniform(25.0, 49.0), 5),
        "last_lng": None if first_txn else round(rng.uniform(-125.0, -67.0), 5),
        "is_fraud": is_fraud,
    }


def generate_features(
    n_rows: int, *, fraud_rate: float = 0.01, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """Generate ``n_rows`` synthetic FeatureRow records as a DataFrame."""
    if n_rows <= 0:
        raise ValueError(f"n_rows must be > 0, got {n_rows}")
    rng = random.Random(seed)
    start = datetime(2026, 5, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(n_rows):
        ts = start + timedelta(seconds=i)  # strictly increasing event time
        rows.append(
            _row(
                rng,
                ts,
                is_fraud=rng.random() < fraud_rate,
                first_txn=rng.random() < 0.05,
            )
        )
    return pd.DataFrame(rows)


def write_synthetic_features(
    path: str, *, n_rows: int, fraud_rate: float = 0.01, seed: int = RANDOM_SEED
) -> str:
    """Generate and write a synthetic feature Parquet file; return its path."""
    df = generate_features(n_rows, fraud_rate=fraud_rate, seed=seed)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate a synthetic FeatureRow parquet")
    p.add_argument("--out", required=True, help="output parquet path")
    p.add_argument("--rows", type=int, default=50_000)
    p.add_argument("--fraud-rate", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=RANDOM_SEED)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    path = write_synthetic_features(
        args.out, n_rows=args.rows, fraud_rate=args.fraud_rate, seed=args.seed
    )
    print(f"wrote {args.rows} synthetic feature rows to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
