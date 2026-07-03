"""Kestrel Phase 3 — distributed model training (Ray + MLflow).

Trains an XGBoost fraud classifier on the Parquet feature rows emitted by the
Phase 2 streaming job, runs a Ray Tune hyperparameter sweep over a Ray Train
``XGBoostTrainer``, logs every trial to MLflow, registers the winner under the
``@challenger`` alias, and gates promotion to ``@champion`` on a fixed golden
validation set (plan §8).
"""
