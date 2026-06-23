"""Shared schema for the drift baseline snapshot.

The training job (producer) and the drift detector (consumer) live in separate
images, so the baseline JSON is their contract. Declaring the key names and a
distribution builder here keeps the two sides in agreement — the baseline is
self-describing (it carries its own bin edges), so the detector bins live traffic
with the exact same edges the baseline was built from.
"""
from __future__ import annotations

# Top-level keys.
KEY_CREATED_AT = "created_at"
KEY_MODEL_VERSION = "model_version"
KEY_N_BINS = "n_bins"
KEY_PREDICTION = "prediction"
KEY_FEATURES = "features"

# Distribution keys.
KEY_BIN_EDGES = "bin_edges"
KEY_BIN_FREQS = "bin_freqs"


def make_distribution(bin_edges: list[float], bin_freqs: list[float]) -> dict:
    """Build a self-describing distribution (monotonic edges + normalized freqs).

    ``bin_freqs`` has one fewer entry than ``bin_edges`` (counts between edges)
    and should already be normalized to sum to 1 (with smoothing applied).
    """
    if len(bin_edges) != len(bin_freqs) + 1:
        raise ValueError(
            f"bin_edges must have one more entry than bin_freqs; got "
            f"{len(bin_edges)} edges, {len(bin_freqs)} freqs"
        )
    return {KEY_BIN_EDGES: list(bin_edges), KEY_BIN_FREQS: list(bin_freqs)}


def validate_baseline(doc: dict) -> None:
    """Raise ValueError if ``doc`` is not a well-formed baseline snapshot."""
    for key in (KEY_PREDICTION, KEY_FEATURES):
        if key not in doc:
            raise ValueError(f"baseline missing required key {key!r}")
    if not isinstance(doc[KEY_FEATURES], dict):
        raise ValueError("baseline 'features' must be a mapping of feature -> distribution")
    _validate_distribution(doc[KEY_PREDICTION])
    for feat, dist in doc[KEY_FEATURES].items():
        _validate_distribution(dist, where=f"features.{feat}")


def _validate_distribution(dist: dict, where: str = "prediction") -> None:
    for key in (KEY_BIN_EDGES, KEY_BIN_FREQS):
        if key not in dist:
            raise ValueError(f"baseline {where} missing {key!r}")
    if len(dist[KEY_BIN_EDGES]) != len(dist[KEY_BIN_FREQS]) + 1:
        raise ValueError(f"baseline {where}: edges must be one longer than freqs")
