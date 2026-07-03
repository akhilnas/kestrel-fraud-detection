"""The train-side feature contract — pandas helpers over the shared contract.

The frozen column lists and imputation constants now live in
``kestrel_contract.contract`` (the single source of truth shared with the
inference service, so the two can never drift apart). This module re-exports
those names — so every existing ``from training.features import ...`` keeps
working — and adds the pandas-specific helpers the training job needs.
"""
from __future__ import annotations

import pandas as pd

# Re-export the shared contract so training code (and its tests) import the
# canonical constants from one place. The inference service imports the same
# names directly from kestrel_contract.
from kestrel_contract.contract import (  # noqa: F401  (re-exported by design)
    EXCLUDED_FROM_MODEL,
    FEATURE_COLUMNS,
    HAS_PRIOR_TXN,
    IDENTIFIER_COLUMNS,
    IMPUTATION_DEFAULTS,
    LABEL_COLUMN,
    NO_PRIOR_TXN_SECONDS,
    SECONDS_SINCE_LAST_TXN,
)


def impute(df: pd.DataFrame) -> pd.DataFrame:
    """Return a NEW frame with nullable feature columns filled (immutability).

    Adds ``has_prior_txn`` (1 when ``seconds_since_last_txn`` was present, else
    0) and replaces missing ``seconds_since_last_txn`` with a high sentinel.
    This mirrors the inference-time ``redis_miss`` semantics: a brand-new user
    has no prior event and the flag tells the model so. The single-row analog
    used at serving time is ``kestrel_contract.contract.impute_row``.
    """
    out = df.copy()
    present = out[SECONDS_SINCE_LAST_TXN].notna() if SECONDS_SINCE_LAST_TXN in out else False
    out[HAS_PRIOR_TXN] = present.astype("int64") if SECONDS_SINCE_LAST_TXN in out else 0
    if SECONDS_SINCE_LAST_TXN in out:
        out[SECONDS_SINCE_LAST_TXN] = (
            out[SECONDS_SINCE_LAST_TXN].fillna(NO_PRIOR_TXN_SECONDS).astype("float64")
        )
    return out


def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)`` for training/evaluation.

    Imputes, selects exactly ``FEATURE_COLUMNS`` (in order), and extracts the
    label. Validates that the label exists and that no identifier or label
    leaks into ``X`` — a guard against accidental target leakage.
    """
    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"label column {LABEL_COLUMN!r} missing from frame")

    imputed = impute(df)
    missing = [c for c in FEATURE_COLUMNS if c not in imputed.columns]
    if missing:
        raise ValueError(f"feature columns missing after imputation: {missing}")

    x = imputed[list(FEATURE_COLUMNS)].copy()
    leaked = set(x.columns) & ({LABEL_COLUMN} | set(IDENTIFIER_COLUMNS))
    if leaked:
        raise ValueError(f"identifier/label leaked into feature matrix: {sorted(leaked)}")

    y = imputed[LABEL_COLUMN].astype("int64")
    return x, y
