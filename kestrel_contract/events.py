"""Authoritative Kafka topic event schemas (plan §9, §10.7).

Encoded once as Pydantic v2 models so every producer and consumer of the
``predictions`` and ``labels`` topics validates against the same contract — no
schema duplication, validation at every boundary. ``docs/schemas.md`` documents
these; this file is the source of truth.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from kestrel_contract.contract import FEATURE_COLUMNS

# label_source values (plan §10.7 labels-topic schema).
LABEL_SOURCE_HUMAN_REVIEW = "human_review"
LABEL_SOURCE_CHARGEBACK = "chargeback"
LABEL_SOURCE_RANDOM_CONTROL = "random_control"

LabelSource = Literal["human_review", "chargeback", "random_control"]

Decision = Literal["block", "review", "approve"]


class PredictionEvent(BaseModel):
    """One event per scored transaction, emitted by the inference service.

    ``features`` is the EXACT vector that was scored: keys are
    ``FEATURE_COLUMNS`` plus the ``redis_miss`` flag. Pinning this to the model
    contract is what makes the §10.7 ``predictions ⨝ labels`` retraining join
    leak-free by construction.
    """

    # protected_namespaces=() silences pydantic's warning about the model_*
    # fields; "model_version"/"model_alias" are domain terms here, not pydantic
    # model attributes.
    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    transaction_id: str
    user_id: str
    served_at: datetime
    model_version: str
    model_alias: str
    prediction: float = Field(ge=0.0, le=1.0)
    decision: Decision
    features: dict[str, float | bool]
    # Inference always leaves this null; the active-learning sampler annotates
    # downstream via the labeling queue, never by mutating this topic.
    selection_tag: Optional[str] = None

    def feature_keys(self) -> set[str]:
        return set(self.features.keys())


# The exact key set the predictions ``features`` block must carry. A unit test
# pins this so inference can never silently diverge from the model contract.
PREDICTION_FEATURE_KEYS = set(FEATURE_COLUMNS) | {"redis_miss"}


class LabelEvent(BaseModel):
    """One label per transaction, emitted to the ``labels`` topic (plan §10.7)."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: str
    label: int = Field(ge=0, le=1)  # 0 = not fraud, 1 = fraud
    label_source: LabelSource
    labeler_id: Optional[str] = None  # null for chargeback / random_control
    labeled_at: datetime
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
