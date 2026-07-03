"""Tests for the pure promotion gate (training/model_registry.decide_promotion)."""
from __future__ import annotations

from training.config import CONTROL_REGRESSION_TOLERANCE, PROMOTION_MARGIN
from training.model_registry import decide_promotion


def test_cold_start_promotes_any_positive_model():
    # No champion -> champion_golden=0.0; any score above the margin promotes.
    assert decide_promotion(0.40, 0.0) is True


def test_within_margin_does_not_promote():
    champ = 0.50
    assert decide_promotion(champ + PROMOTION_MARGIN / 2, champ) is False


def test_clears_margin_promotes():
    champ = 0.50
    assert decide_promotion(champ + PROMOTION_MARGIN + 0.001, champ) is True


def test_control_regression_blocks_promotion():
    # Beats golden, but control slice regresses beyond tolerance -> blocked.
    assert (
        decide_promotion(
            0.70,
            0.50,
            challenger_control=0.40,
            champion_control=0.40 + CONTROL_REGRESSION_TOLERANCE + 0.01,
        )
        is False
    )


def test_control_within_tolerance_allows_promotion():
    assert (
        decide_promotion(
            0.70,
            0.50,
            challenger_control=0.50 - CONTROL_REGRESSION_TOLERANCE / 2,
            champion_control=0.50,
        )
        is True
    )


def test_absent_control_degrades_to_golden_only():
    # v0 has no control slice; gate must not block on it.
    assert decide_promotion(0.70, 0.50, None, None) is True
