"""Tests for the topic event schemas (kestrel_contract.events)."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from kestrel_contract.contract import FEATURE_COLUMNS
from kestrel_contract.events import (
    LABEL_SOURCE_HUMAN_REVIEW,
    PREDICTION_FEATURE_KEYS,
    LabelEvent,
    PredictionEvent,
)


def _features() -> dict:
    feats = {c: 1.0 for c in FEATURE_COLUMNS}
    feats["redis_miss"] = False
    return feats


def test_prediction_feature_keys_pin_matches_contract():
    # The anti-skew pin: predictions.features must be exactly the 13 model
    # features plus redis_miss — nothing dropped, nothing extra.
    assert PREDICTION_FEATURE_KEYS == set(FEATURE_COLUMNS) | {"redis_miss"}


def test_prediction_event_roundtrip():
    ev = PredictionEvent(
        transaction_id="t1",
        user_id="u1",
        served_at=datetime(2026, 6, 7, tzinfo=timezone.utc),
        model_version="7",
        model_alias="champion",
        prediction=0.87,
        decision="block",
        features=_features(),
    )
    assert ev.selection_tag is None
    restored = PredictionEvent.model_validate_json(ev.model_dump_json())
    assert restored.feature_keys() == PREDICTION_FEATURE_KEYS


def test_prediction_event_rejects_out_of_range_probability():
    with pytest.raises(ValidationError):
        PredictionEvent(
            transaction_id="t1",
            user_id="u1",
            served_at=datetime.now(timezone.utc),
            model_version="7",
            model_alias="champion",
            prediction=1.5,
            decision="block",
            features=_features(),
        )


def test_prediction_event_rejects_extra_fields():
    with pytest.raises(ValidationError):
        PredictionEvent(
            transaction_id="t1",
            user_id="u1",
            served_at=datetime.now(timezone.utc),
            model_version="7",
            model_alias="champion",
            prediction=0.5,
            decision="review",
            features=_features(),
            surprise="boom",
        )


def test_label_event_roundtrip():
    ev = LabelEvent(
        transaction_id="t1",
        label=1,
        label_source=LABEL_SOURCE_HUMAN_REVIEW,
        labeler_id="reviewer_42",
        labeled_at=datetime(2026, 6, 7, tzinfo=timezone.utc),
        confidence=0.95,
    )
    restored = LabelEvent.model_validate_json(ev.model_dump_json())
    assert restored.label == 1
    assert restored.label_source == "human_review"


def test_label_event_rejects_bad_source():
    with pytest.raises(ValidationError):
        LabelEvent(
            transaction_id="t1",
            label=0,
            label_source="guess",
            labeled_at=datetime.now(timezone.utc),
        )
