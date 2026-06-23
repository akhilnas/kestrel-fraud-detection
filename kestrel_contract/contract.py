"""The train/serve feature contract — declared exactly once, shared by all.

Every column the model sees is declared here. If a feature is fed to the model
at inference time but is not produced here (or vice versa), that is train/serve
skew — the bug class this module exists to prevent.

v0 (bootstrap) contract — deliberately lean and skew-free:
  The Phase-2 Parquet rows (FeatureRow.scala) do NOT carry
  ``distance_from_last_txn_km`` (inference-handler-computed) or ``amount_zscore``
  (a nightly batch job), and they carry only the *previous* event's
  ``last_lat``/``last_lng`` (raw coordinates, not a distance). None of these can
  be reconstructed without skew, so v0 EXCLUDES them. They re-enter only in the
  §10.7 ``predictions ⨝ labels`` mode, where the predictions topic logs the exact
  feature vector that was scored. This module is the single place that changes.

This file is pandas-free on purpose: the latency-critical inference service
imports it without dragging in the training stack. The pandas helpers
(``impute``/``build_feature_matrix``) live in ``training/features.py``, which
re-exports the constants below.
"""
from __future__ import annotations

# Carried for ordering / joining / debugging, never fed to the model.
IDENTIFIER_COLUMNS = ("transaction_id", "user_id", "event_ts")

LABEL_COLUMN = "is_fraud"

# Columns present in the Parquet but intentionally NOT model features (see
# module docstring). Named so tests and docs reference one list, and so the
# §10.7 mode can promote individual entries out of it.
EXCLUDED_FROM_MODEL = ("last_lat", "last_lng")

# Always-present numeric features straight from FeatureRow.scala.
_BASE_FEATURES = (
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
)

# Nullable in the source (null on a user's first-ever transaction); imputed
# alongside a companion missingness flag.
SECONDS_SINCE_LAST_TXN = "seconds_since_last_txn"
HAS_PRIOR_TXN = "has_prior_txn"

# The exact, ordered list the model is trained and served on. Order is frozen
# because XGBoost DMatrix columns are positional — a silent reordering between
# train and serve is undetectable skew.
FEATURE_COLUMNS = (*_BASE_FEATURES, SECONDS_SINCE_LAST_TXN, HAS_PRIOR_TXN)

# A sentinel far above the 1h feature horizon: "no prior transaction" must not
# read as "one second ago" (which a 0 fill would). The HAS_PRIOR_TXN flag is the
# signal the model should actually key on; this keeps the numeric column sane.
NO_PRIOR_TXN_SECONDS = 7 * 24 * 3600  # one week, in seconds

IMPUTATION_DEFAULTS = {SECONDS_SINCE_LAST_TXN: NO_PRIOR_TXN_SECONDS}


def impute_row(raw: dict[str, float | None]) -> dict[str, float]:
    """Impute a single feature row (pandas-free analog of ``features.impute``).

    Takes a dict carrying at least the base features and (optionally) a
    ``seconds_since_last_txn`` that may be ``None`` for a brand-new user. Returns
    a NEW dict containing exactly ``FEATURE_COLUMNS`` (in order), with:

    - ``has_prior_txn`` set to 1 when ``seconds_since_last_txn`` was present
      (not None), else 0 — mirroring the inference ``redis_miss`` semantics;
    - ``seconds_since_last_txn`` filled with ``NO_PRIOR_TXN_SECONDS`` when None;
    - every base feature defaulted to 0.0 when absent (a cold-start Redis miss).

    Validates nothing is silently dropped: the returned dict's keys are exactly
    ``FEATURE_COLUMNS``.
    """
    secs = raw.get(SECONDS_SINCE_LAST_TXN)
    has_prior = 0 if secs is None else 1
    filled_secs = float(NO_PRIOR_TXN_SECONDS) if secs is None else float(secs)

    out: dict[str, float] = {}
    for col in _BASE_FEATURES:
        value = raw.get(col)
        out[col] = 0.0 if value is None else float(value)
    out[SECONDS_SINCE_LAST_TXN] = filled_secs
    out[HAS_PRIOR_TXN] = float(has_prior)
    return out


def feature_vector(imputed: dict[str, float]) -> list[float]:
    """Project an imputed row into a positional vector in ``FEATURE_COLUMNS`` order.

    The order is the contract; this is the only place that turns the named dict
    into the positional list XGBoost consumes.
    """
    missing = [c for c in FEATURE_COLUMNS if c not in imputed]
    if missing:
        raise ValueError(f"imputed row missing feature columns: {missing}")
    return [float(imputed[c]) for c in FEATURE_COLUMNS]
