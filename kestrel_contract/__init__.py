"""Kestrel shared contract — the single source of truth for the train/serve
feature contract and the Kafka topic event schemas.

This package is intentionally tiny and dependency-light (stdlib + pydantic). It
is imported by BOTH the training job and the inference service so the feature
vector that is trained on and the feature vector that is scored can never drift
apart — the train/serve-skew bug class this package exists to prevent.
"""
from kestrel_contract.contract import (
    EXCLUDED_FROM_MODEL,
    FEATURE_COLUMNS,
    HAS_PRIOR_TXN,
    IDENTIFIER_COLUMNS,
    IMPUTATION_DEFAULTS,
    LABEL_COLUMN,
    NO_PRIOR_TXN_SECONDS,
    SECONDS_SINCE_LAST_TXN,
    impute_row,
)
from kestrel_contract.events import (
    LABEL_SOURCE_CHARGEBACK,
    LABEL_SOURCE_HUMAN_REVIEW,
    LABEL_SOURCE_RANDOM_CONTROL,
    LabelEvent,
    LabelSource,
    PredictionEvent,
)

__all__ = [
    "EXCLUDED_FROM_MODEL",
    "FEATURE_COLUMNS",
    "HAS_PRIOR_TXN",
    "IDENTIFIER_COLUMNS",
    "IMPUTATION_DEFAULTS",
    "LABEL_COLUMN",
    "NO_PRIOR_TXN_SECONDS",
    "SECONDS_SINCE_LAST_TXN",
    "impute_row",
    "LABEL_SOURCE_CHARGEBACK",
    "LABEL_SOURCE_HUMAN_REVIEW",
    "LABEL_SOURCE_RANDOM_CONTROL",
    "LabelEvent",
    "LabelSource",
    "PredictionEvent",
]
