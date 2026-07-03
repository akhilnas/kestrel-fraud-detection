"""MLflow model registration + the champion/challenger promotion gate (plan §8).

The gate decision (``decide_promotion``) is a pure function so it can be unit
tested exhaustively without a live MLflow. The side-effecting wrapper
(``register_and_promote_if_better``) handles the MLflow 2.x alias workflow:
register the winning run's model, alias it ``@challenger``, score it against the
incumbent ``@champion`` on the fixed golden validation set, and promote only if
it clears the gate.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from .config import (
    ALIAS_CHALLENGER,
    ALIAS_CHAMPION,
    CONTROL_REGRESSION_TOLERANCE,
    MODEL_NAME,
    PROMOTION_MARGIN,
)
from .evaluation import evaluate
from .features import build_feature_matrix

log = logging.getLogger("kestrel.training.registry")


@dataclass(frozen=True)
class PromotionResult:
    """Outcome of the registration + promotion gate."""

    version: str
    promoted: bool
    challenger_golden_auc_pr: float
    champion_golden_auc_pr: float


def decide_promotion(
    challenger_golden: float,
    champion_golden: float,
    challenger_control: float | None = None,
    champion_control: float | None = None,
    *,
    margin: float = PROMOTION_MARGIN,
    tolerance: float = CONTROL_REGRESSION_TOLERANCE,
) -> bool:
    """Promote the challenger iff it meaningfully beats the champion on the
    golden set AND does not regress on the random-control slice.

    The control clause is vacuously satisfied when either control score is
    absent — v0 has no control slice (it arrives with the Phase 5 active-learning
    sampler, plan §10.7), so the gate degrades to golden-only while keeping the
    Phase-5-ready signature. Cold start (no champion) is expressed by passing
    ``champion_golden=0.0``.
    """
    golden_ok = challenger_golden > champion_golden + margin
    if challenger_control is None or champion_control is None:
        control_ok = True
    else:
        control_ok = challenger_control >= champion_control - tolerance
    return golden_ok and control_ok


def _ensure_registered_model(client: MlflowClient) -> None:
    """Create the registered model if it does not already exist (idempotent)."""
    try:
        client.create_registered_model(MODEL_NAME)
        log.info("created registered model %r", MODEL_NAME)
    except MlflowException:
        # Already exists — the common steady-state case.
        log.debug("registered model %r already exists", MODEL_NAME)


def _auc_pr_on(model, frame: pd.DataFrame) -> float:
    x, y = build_feature_matrix(frame)
    return evaluate(model, x, y)["auc_pr"]


def _load_champion():
    """Load the current champion model, or ``None`` on cold start."""
    try:
        return mlflow.xgboost.load_model(f"models:/{MODEL_NAME}@{ALIAS_CHAMPION}")
    except MlflowException:
        log.info("no @champion yet (cold start)")
        return None


def register_and_promote_if_better(
    client: MlflowClient,
    run_id: str,
    golden: pd.DataFrame,
    config,
    control: pd.DataFrame | None = None,
) -> PromotionResult:
    """Register the run's model as ``@challenger`` and promote if it clears the gate.

    Uses ``create_model_version`` (not ``get_latest_versions``, which is racy
    under concurrent training) so the new version is known deterministically.
    """
    _ensure_registered_model(client)

    mv = client.create_model_version(
        name=MODEL_NAME, source=f"runs:/{run_id}/model", run_id=run_id
    )
    client.set_registered_model_alias(MODEL_NAME, ALIAS_CHALLENGER, mv.version)
    log.info("registered version %s as @%s", mv.version, ALIAS_CHALLENGER)

    challenger = mlflow.xgboost.load_model(f"models:/{MODEL_NAME}@{ALIAS_CHALLENGER}")
    champion = _load_champion()

    chall_golden = _auc_pr_on(challenger, golden)
    champ_golden = _auc_pr_on(champion, golden) if champion is not None else 0.0

    chall_control = champ_control = None
    if control is not None and champion is not None:
        chall_control = _auc_pr_on(challenger, control)
        champ_control = _auc_pr_on(champion, control)

    promote = decide_promotion(
        chall_golden, champ_golden, chall_control, champ_control
    )
    if promote:
        client.set_registered_model_alias(MODEL_NAME, ALIAS_CHAMPION, mv.version)
        log.info("PROMOTED version %s to @%s", mv.version, ALIAS_CHAMPION)
    else:
        log.info(
            "version %s NOT promoted (challenger golden=%.4f vs champion=%.4f)",
            mv.version,
            chall_golden,
            champ_golden,
        )

    return PromotionResult(
        version=mv.version,
        promoted=promote,
        challenger_golden_auc_pr=chall_golden,
        champion_golden_auc_pr=champ_golden,
    )
