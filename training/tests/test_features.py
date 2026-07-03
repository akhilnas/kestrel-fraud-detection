"""Tests for the train/serve feature contract (training/features.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from training.features import (
    EXCLUDED_FROM_MODEL,
    FEATURE_COLUMNS,
    HAS_PRIOR_TXN,
    IDENTIFIER_COLUMNS,
    LABEL_COLUMN,
    NO_PRIOR_TXN_SECONDS,
    SECONDS_SINCE_LAST_TXN,
    build_feature_matrix,
    impute,
)


def test_skew_columns_excluded_from_feature_set():
    # The whole point of the lean v0 contract: these must never reach the model.
    for col in (*EXCLUDED_FROM_MODEL, "distance_from_last_txn_km", "amount_zscore"):
        assert col not in FEATURE_COLUMNS


def test_identifiers_and_label_excluded_from_feature_set():
    for col in (*IDENTIFIER_COLUMNS, LABEL_COLUMN):
        assert col not in FEATURE_COLUMNS


def test_impute_fills_sentinel_and_sets_flag(features_df):
    out = impute(features_df)
    # has_prior_txn is 0 exactly where the source was null.
    null_mask = features_df[SECONDS_SINCE_LAST_TXN].isna()
    assert (out.loc[null_mask, HAS_PRIOR_TXN] == 0).all()
    assert (out.loc[~null_mask, HAS_PRIOR_TXN] == 1).all()
    # Nulls are filled with the high sentinel, never 0.
    assert (out.loc[null_mask, SECONDS_SINCE_LAST_TXN] == NO_PRIOR_TXN_SECONDS).all()
    assert out[SECONDS_SINCE_LAST_TXN].notna().all()


def test_impute_does_not_mutate_input(features_df):
    before = features_df.copy(deep=True)
    _ = impute(features_df)
    pd.testing.assert_frame_equal(features_df, before)
    assert HAS_PRIOR_TXN not in features_df.columns


def test_build_feature_matrix_shape_and_order(features_df):
    x, y = build_feature_matrix(features_df)
    assert list(x.columns) == list(FEATURE_COLUMNS)  # order is part of the contract
    assert len(x) == len(features_df)
    assert set(np.unique(y)).issubset({0, 1})


def test_build_feature_matrix_requires_label(features_df):
    with pytest.raises(ValueError, match="label column"):
        build_feature_matrix(features_df.drop(columns=[LABEL_COLUMN]))
