"""Tests for loading + chronological splitting (training/data_loader.py)."""
from __future__ import annotations

import pandas as pd
import pytest

from training.data_loader import (
    chronological_split,
    load_parquet,
    make_golden_set,
)


def test_load_parquet_roundtrip(synthetic_parquet):
    df = load_parquet(synthetic_parquet)
    assert len(df) == 2_000
    assert "is_fraud" in df.columns


def test_load_parquet_missing_path():
    with pytest.raises(FileNotFoundError):
        load_parquet("/no/such/path.parquet")


def test_load_parquet_rejects_missing_columns(tmp_path):
    bad = tmp_path / "bad.parquet"
    pd.DataFrame({"user_id": ["u1"], "amount": [1.0]}).to_parquet(bad, index=False)
    with pytest.raises(ValueError, match="missing required FeatureRow columns"):
        load_parquet(str(bad))


def test_load_parquet_rejects_empty(tmp_path):
    empty = tmp_path / "empty.parquet"
    pd.DataFrame({"event_ts": pd.to_datetime([])}).to_parquet(empty, index=False)
    with pytest.raises(ValueError, match="no rows"):
        load_parquet(str(empty))


def test_chronological_split_boundaries(features_df):
    split = chronological_split(features_df, 0.70, 0.15)
    n = len(features_df)
    assert len(split.train) == int(n * 0.70)
    assert len(split.val) == int(n * 0.15)
    # No rows lost; partitions sum to the whole.
    assert len(split.train) + len(split.val) + len(split.test) == n


def test_chronological_split_is_time_ordered(features_df):
    # Shuffle the input; the split must still be globally time-ordered.
    shuffled = features_df.sample(frac=1.0, random_state=1).reset_index(drop=True)
    split = chronological_split(shuffled, 0.70, 0.15)
    assert split.train["event_ts"].max() <= split.val["event_ts"].min()
    assert split.val["event_ts"].max() <= split.test["event_ts"].min()


def test_make_golden_set_writes_once_and_is_stable(features_df, tmp_path):
    path = str(tmp_path / "golden" / "golden.parquet")
    first = make_golden_set(features_df.head(100), path)
    # A second call with different data must NOT overwrite the frozen golden set.
    second = make_golden_set(features_df.tail(50), path)
    pd.testing.assert_frame_equal(
        first.reset_index(drop=True), second.reset_index(drop=True)
    )
    assert len(second) == 100
