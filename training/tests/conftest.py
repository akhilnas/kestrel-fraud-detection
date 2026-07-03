"""Shared fixtures for the training test suite."""
from __future__ import annotations

import pandas as pd
import pytest

from training.synthetic import generate_features, write_synthetic_features


@pytest.fixture
def features_df() -> pd.DataFrame:
    """A seeded synthetic FeatureRow frame (deterministic across runs)."""
    return generate_features(2_000, fraud_rate=0.05, seed=7)


@pytest.fixture
def synthetic_parquet(tmp_path) -> str:
    """A seeded synthetic FeatureRow parquet written to a tmp path."""
    out = tmp_path / "features.parquet"
    return write_synthetic_features(str(out), n_rows=2_000, fraud_rate=0.05, seed=7)
