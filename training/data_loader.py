"""Load training data, validate its schema, and split it chronologically.

The v0 data source is the Parquet feature store written by the Phase-2 streaming
job (one labeled ``FeatureRow`` per transaction). The steady-state
``predictions ⨝ labels`` source (plan §10.7) depends on Phase 4/5 topics that do
not exist yet; ``load_for_training`` dispatches to it but it raises
``NotImplementedError`` for now.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import pandas as pd

from .config import DATA_SOURCE_JOIN, DATA_SOURCE_PARQUET, TrainingConfig
from .features import IDENTIFIER_COLUMNS, LABEL_COLUMN

log = logging.getLogger("kestrel.training.data")

# The full FeatureRow.scala contract. Presence is validated; dtypes are left to
# pandas/XGBoost because nullable Spark longs surface as float64 in pandas and
# strict dtype matching would be brittle across the Spark->Parquet->pandas hop.
REQUIRED_COLUMNS = (
    "transaction_id",
    "user_id",
    "event_ts",
    "hour_of_day",
    "amount",
    "txn_count_1m",
    "txn_count_5m",
    "txn_count_1h",
    "amount_sum_1h",
    "amount_avg_1h",
    "amount_max_1h",
    "distinct_merchants_1h",
    "distinct_merchant_categories_1h",
    "distinct_locations_1h",
    "seconds_since_last_txn",
    "last_lat",
    "last_lng",
    "is_fraud",
)

TIME_COLUMN = "event_ts"


@dataclass(frozen=True)
class Split:
    """Immutable chronological train/val/test partition."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def load_parquet(path: str) -> pd.DataFrame:
    """Read and validate the Parquet feature store at ``path``.

    Validates at the boundary (coding-style rule): the path must exist, the
    frame must be non-empty, and every ``REQUIRED_COLUMNS`` entry must be
    present. Fails fast with a clear message otherwise.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"parquet path does not exist: {path}")

    df = pd.read_parquet(path)
    if df.empty:
        raise ValueError(f"parquet at {path} contains no rows")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"parquet at {path} is missing required FeatureRow columns: {missing}"
        )

    log.info("loaded %d feature rows from %s", len(df), path)
    return df


def chronological_split(
    df: pd.DataFrame,
    train_frac: float,
    val_frac: float,
    *,
    time_col: str = TIME_COLUMN,
) -> Split:
    """Split sorted-by-time into train / val / test (no randomness).

    Fraud is time-dependent, so a random split would leak future information
    (plan §8, line 603). Rows are sorted ascending by ``time_col`` and sliced:
    first ``train_frac``, next ``val_frac``, remainder is test.
    """
    if time_col not in df.columns:
        raise ValueError(f"time column {time_col!r} missing; cannot split chronologically")

    ordered = df.sort_values(time_col, kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return Split(
        train=ordered.iloc[:n_train].reset_index(drop=True),
        val=ordered.iloc[n_train : n_train + n_val].reset_index(drop=True),
        test=ordered.iloc[n_train + n_val :].reset_index(drop=True),
    )


def load_for_training(config: TrainingConfig) -> pd.DataFrame:
    """Load the raw labeled frame for the configured data source."""
    if config.data_source == DATA_SOURCE_PARQUET:
        return load_parquet(config.parquet_path)
    if config.data_source == DATA_SOURCE_JOIN:
        # Steady-state: reconstruct rows from the served predictions joined with
        # the labels that eventually arrived (plan §10.7). Imported lazily so the
        # v0 parquet path has no extra import cost.
        from .join_source import load_joined

        return load_joined(config)
    raise ValueError(f"unknown data_source: {config.data_source!r}")


def make_golden_set(df: pd.DataFrame, path: str) -> pd.DataFrame:
    """Persist a fixed golden validation set, writing it only once.

    The golden set is the promotion gate's invariant yardstick (plan line 662):
    every model is judged on the same bytes. If the file already exists it is
    loaded and never overwritten; otherwise ``df`` is written.
    """
    if os.path.exists(path):
        log.info("golden validation set already exists at %s; loading existing", path)
        return load_golden_set(path)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_parquet(path, index=False)
    log.info("wrote golden validation set (%d rows) to %s", len(df), path)
    return df


def load_golden_set(path: str) -> pd.DataFrame:
    """Load a previously persisted golden validation set."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"golden validation set not found: {path}")
    df = pd.read_parquet(path)
    if LABEL_COLUMN not in df.columns or any(
        c not in df.columns for c in IDENTIFIER_COLUMNS
    ):
        raise ValueError(f"golden set at {path} is not a valid FeatureRow frame")
    return df
