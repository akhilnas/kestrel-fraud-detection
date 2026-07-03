"""End-to-end smoke train on synthetic data (marked slow).

Heavy: spins up Ray + MLflow. Excluded from the fast suite via the ``slow``
marker; run explicitly with ``pytest training/tests -m slow``. Proves the whole
pipeline wires together: sweep runs, a model is logged, registered, and (cold
start) promoted to @champion.
"""
from __future__ import annotations

import pytest

from training.config import TrainingConfig
from training.synthetic import write_synthetic_features

pytestmark = pytest.mark.slow


def test_end_to_end_cold_start_promotes(tmp_path, monkeypatch):
    # Keep MLflow's default artifact root (./mlruns) inside the tmp dir.
    monkeypatch.chdir(tmp_path)

    parquet = write_synthetic_features(
        str(tmp_path / "features.parquet"), n_rows=3_000, fraud_rate=0.05, seed=11
    )
    config = TrainingConfig(
        parquet_path=parquet,
        golden_set_path=str(tmp_path / "golden" / "golden.parquet"),
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
        experiment_name="kestrel_smoke",
        num_samples=2,
        num_workers=1,
        max_concurrent_trials=1,
    )

    # Import here so the fast suite never imports Ray/MLflow-heavy train module.
    from mlflow.tracking import MlflowClient

    from training.config import MODEL_NAME
    from training.train import run_training

    promoted = run_training(config)
    assert promoted is True  # cold start: no incumbent champion to beat

    client = MlflowClient(tracking_uri=config.tracking_uri)
    versions = client.search_model_versions(f"name = '{MODEL_NAME}'")
    assert len(versions) >= 1
    champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    assert champion is not None
