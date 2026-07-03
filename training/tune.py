"""Ray Tune hyperparameter sweep over a Ray Train ``XGBoostTrainer`` (plan §8).

Each Tune trial trains an XGBoost model with Ray Train (data-parallel across
``num_workers``). The ASHA scheduler kills weak trials early on the per-round
``valid-aucpr`` metric. Every trial is logged to MLflow via the AIR
``MLflowLoggerCallback`` (one MLflow run per trial — the experiment-tree the
plan wants screenshotted). The winning booster is recovered from the best
trial's checkpoint for final evaluation + registration in ``train.py``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd
import ray
import xgboost as xgb
from ray import tune
from ray.air.integrations.mlflow import MLflowLoggerCallback
from ray.train import RunConfig, ScalingConfig
from ray.train.xgboost import XGBoostTrainer
from ray.tune import Tuner, TuneConfig
from ray.tune.schedulers import ASHAScheduler

from .config import (
    ASHA_GRACE_PERIOD,
    ASHA_REDUCTION_FACTOR,
    MAX_BOOST_ROUNDS,
    RANDOM_SEED,
    TUNE_METRIC,
    TUNE_MODE,
    TrainingConfig,
)
from .data_loader import Split
from .features import FEATURE_COLUMNS, LABEL_COLUMN, build_feature_matrix

log = logging.getLogger("kestrel.training.tune")

# Static XGBoost params shared by every trial. eval_metric "aucpr" on the
# dataset named "valid" is what surfaces as the "valid-aucpr" report key.
_STATIC_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": ["aucpr"],
    "tree_method": "hist",
    "seed": RANDOM_SEED,
}


@dataclass(frozen=True)
class SweepResult:
    """Outcome of a sweep: the winning booster and its validation score."""

    booster: xgb.Booster
    best_config: dict
    best_val_auc_pr: float


def _model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Assemble a frame of exactly the model features + label for Ray Datasets."""
    x, y = build_feature_matrix(df)
    frame = x.copy()
    frame[LABEL_COLUMN] = y.values
    return frame


def build_param_space() -> dict:
    """Search space (plan §8, line 587). Replaces the trainer's ``params`` per
    trial, so the static params are merged in here too."""
    return {
        "params": {
            **_STATIC_PARAMS,
            "max_depth": tune.randint(3, 11),
            "eta": tune.loguniform(1e-3, 3e-1),
            "subsample": tune.uniform(0.5, 1.0),
            "colsample_bytree": tune.uniform(0.5, 1.0),
            # scale_pos_weight handles the ~1% class imbalance (plan §8).
            "scale_pos_weight": tune.uniform(1.0, 100.0),
        }
    }


def build_scheduler() -> ASHAScheduler:
    """ASHA over boosting rounds (the per-round ``training_iteration``)."""
    return ASHAScheduler(
        time_attr="training_iteration",
        max_t=MAX_BOOST_ROUNDS,
        grace_period=ASHA_GRACE_PERIOD,
        reduction_factor=ASHA_REDUCTION_FACTOR,
    )


def run_sweep(split: Split, config: TrainingConfig) -> SweepResult:
    """Run the Tune sweep and return the winning booster + score."""
    train_ds = ray.data.from_pandas(_model_frame(split.train))
    valid_ds = ray.data.from_pandas(_model_frame(split.val))

    trainer = XGBoostTrainer(
        scaling_config=ScalingConfig(
            num_workers=config.num_workers,
            resources_per_worker={"CPU": config.cpus_per_worker},
        ),
        label_column=LABEL_COLUMN,
        params=dict(_STATIC_PARAMS),  # overridden per-trial by the param_space
        datasets={"train": train_ds, "valid": valid_ds},
        num_boost_round=MAX_BOOST_ROUNDS,
    )

    tuner = Tuner(
        trainer,
        param_space=build_param_space(),
        tune_config=TuneConfig(
            metric=TUNE_METRIC,
            mode=TUNE_MODE,
            num_samples=config.num_samples,
            scheduler=build_scheduler(),
            max_concurrent_trials=config.max_concurrent_trials,
        ),
        run_config=RunConfig(
            name=config.experiment_name,
            callbacks=[
                MLflowLoggerCallback(
                    tracking_uri=config.tracking_uri,
                    experiment_name=config.experiment_name,
                    save_artifact=False,
                    tags={"git_commit": config.git_commit, "model_type": "xgboost"},
                )
            ],
        ),
    )

    results = tuner.fit()
    best = results.get_best_result(metric=TUNE_METRIC, mode=TUNE_MODE)
    if best.checkpoint is None:
        raise RuntimeError("sweep produced no checkpoint; all trials may have failed")

    booster = XGBoostTrainer.get_model(best.checkpoint)
    best_score = float(best.metrics.get(TUNE_METRIC, 0.0))
    log.info(
        "best trial %s -> %s=%.4f", best.metrics.get("trial_id", "?"), TUNE_METRIC, best_score
    )
    return SweepResult(
        booster=booster,
        best_config=dict(best.config.get("params", {})),
        best_val_auc_pr=best_score,
    )
