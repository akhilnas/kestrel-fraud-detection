"""Tests for the pure metrics (training/evaluation.py)."""
from __future__ import annotations

import numpy as np
import pytest

from training.evaluation import auc_pr, precision_at_k


def test_auc_pr_perfect_ranker_is_one():
    y_true = [0, 0, 1, 1]
    y_score = [0.1, 0.2, 0.8, 0.9]  # all positives ranked above all negatives
    assert auc_pr(y_true, y_score) == pytest.approx(1.0)


def test_auc_pr_single_class_returns_zero():
    # No positives -> undefined; we return 0.0 so it can't win the gate.
    assert auc_pr([0, 0, 0], [0.1, 0.5, 0.9]) == 0.0


def test_auc_pr_rejects_empty():
    with pytest.raises(ValueError, match="empty"):
        auc_pr([], [])


def test_precision_at_k_basic():
    y_true = np.array([1, 0, 1, 0, 1])
    y_score = np.array([0.9, 0.8, 0.7, 0.6, 0.1])
    # top-3 by score = indices 0,1,2 with labels 1,0,1 -> 2/3.
    assert precision_at_k(y_true, y_score, k=3) == pytest.approx(2 / 3)


def test_precision_at_k_clamps_k_above_n():
    y_true = np.array([1, 0])
    y_score = np.array([0.9, 0.1])
    # k clamped to 2 -> precision over the whole set = 0.5.
    assert precision_at_k(y_true, y_score, k=10) == pytest.approx(0.5)


def test_precision_at_k_rejects_nonpositive_k():
    with pytest.raises(ValueError, match="k must be"):
        precision_at_k([1, 0], [0.9, 0.1], k=0)


def test_precision_at_k_rejects_empty():
    with pytest.raises(ValueError, match="empty"):
        precision_at_k([], [], k=1)
