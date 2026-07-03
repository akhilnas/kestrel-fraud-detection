"""Pure evaluation metrics (plan §8, "Metric Choice").

AUC-PR is the primary metric because fraud is heavily imbalanced (~1%): accuracy
is meaningless and AUC-ROC is dominated by easy negatives. Precision@k mirrors a
fraud team's fixed daily review capacity.

Nothing here touches Ray or MLflow, so every function is unit-testable in
isolation against hand-computed arrays.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

from .config import PRECISION_AT_K


class _Scorer(Protocol):
    def predict(self, data):  # pragma: no cover - structural type only
        ...


def auc_pr(y_true, y_score) -> float:
    """Area under the precision-recall curve.

    Uses ``average_precision_score`` — the unbiased estimator of AUC-PR — rather
    than trapezoidal ``auc(recall, precision)``, which is optimistically biased.
    """
    y_true = np.asarray(y_true)
    if y_true.size == 0:
        raise ValueError("cannot compute auc_pr on empty input")
    if len(np.unique(y_true)) < 2:
        # average_precision_score is undefined without both classes; report 0.0
        # so a degenerate slice never spuriously "wins" the promotion gate.
        return 0.0
    return float(average_precision_score(y_true, np.asarray(y_score)))


def precision_at_k(y_true, y_score, k: int = PRECISION_AT_K) -> float:
    """Precision among the ``k`` highest-scored items.

    ``k`` is clamped to the sample size; ``k <= 0`` is a caller error.
    """
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}")
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if y_true.size == 0:
        raise ValueError("cannot compute precision_at_k on empty input")
    k = min(k, y_true.size)
    top_idx = np.argsort(y_score)[::-1][:k]
    return float(y_true[top_idx].sum() / k)


def _predict_scores(model: _Scorer, x: pd.DataFrame) -> np.ndarray:
    """Score a feature frame, handling both raw Booster and sklearn-style APIs."""
    if isinstance(model, xgb.Booster):
        return np.asarray(model.predict(xgb.DMatrix(x)))
    return np.asarray(model.predict(x))


def evaluate(model: _Scorer, x: pd.DataFrame, y) -> dict[str, float]:
    """Return ``{"auc_pr", "precision_at_k"}`` for ``model`` on ``(x, y)``."""
    scores = _predict_scores(model, x)
    return {
        "auc_pr": auc_pr(y, scores),
        "precision_at_k": precision_at_k(y, scores),
    }
