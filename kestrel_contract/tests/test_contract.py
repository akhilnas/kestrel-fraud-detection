"""Tests for the shared feature contract (kestrel_contract.contract)."""
from __future__ import annotations

import pytest

from kestrel_contract.contract import (
    EXCLUDED_FROM_MODEL,
    FEATURE_COLUMNS,
    HAS_PRIOR_TXN,
    NO_PRIOR_TXN_SECONDS,
    SECONDS_SINCE_LAST_TXN,
    feature_vector,
    impute_row,
)

_BASE = {
    "hour_of_day": 10,
    "amount": 123.45,
    "txn_count_1m": 0,
    "txn_count_5m": 2,
    "txn_count_1h": 7,
    "amount_sum_1h": 288.4,
    "amount_avg_1h": 41.2,
    "amount_max_1h": 95.0,
    "distinct_merchants_1h": 3,
    "distinct_merchant_categories_1h": 2,
    "distinct_locations_1h": 2,
}


def test_skew_columns_excluded():
    for col in (*EXCLUDED_FROM_MODEL, "distance_from_last_txn_km", "amount_zscore"):
        assert col not in FEATURE_COLUMNS


def test_impute_row_with_prior_txn():
    out = impute_row({**_BASE, SECONDS_SINCE_LAST_TXN: 312})
    assert set(out) == set(FEATURE_COLUMNS)  # exactly the contract, nothing more
    assert out[HAS_PRIOR_TXN] == 1.0
    assert out[SECONDS_SINCE_LAST_TXN] == 312.0


def test_impute_row_cold_start_uses_sentinel_not_zero():
    out = impute_row({**_BASE, SECONDS_SINCE_LAST_TXN: None})
    assert out[HAS_PRIOR_TXN] == 0.0
    assert out[SECONDS_SINCE_LAST_TXN] == float(NO_PRIOR_TXN_SECONDS)


def test_impute_row_missing_base_features_default_zero():
    # A total Redis miss: only seconds provided as None.
    out = impute_row({SECONDS_SINCE_LAST_TXN: None})
    assert out["txn_count_1h"] == 0.0
    assert out["amount"] == 0.0
    assert set(out) == set(FEATURE_COLUMNS)


def test_feature_vector_order_matches_contract():
    out = impute_row({**_BASE, SECONDS_SINCE_LAST_TXN: 5})
    vec = feature_vector(out)
    assert vec == [float(out[c]) for c in FEATURE_COLUMNS]
    assert len(vec) == len(FEATURE_COLUMNS)


def test_feature_vector_rejects_incomplete_row():
    with pytest.raises(ValueError, match="missing feature columns"):
        feature_vector({"amount": 1.0})
