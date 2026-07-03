"""Phase 3 training entry point (plan §8).

Orchestrates the v0 bootstrap pipeline end to end:

    load parquet -> chronological split -> persist golden set -> Ray Tune sweep
    -> evaluate winner -> log model to MLflow -> register @challenger
    -> promotion gate -> @champion

Run:  python -m training.train [--parquet-path ...] [--num-samples ...]
"""
from __future__ import annotations

import argparse
import logging
import sys

import mlflow
import ray
from mlflow.tracking import MlflowClient

from .config import TrainingConfig, config_from_env
from .data_loader import (
    chronological_split,
    load_for_training,
    make_golden_set,
)
from .evaluation import evaluate
from .features import build_feature_matrix
from .model_registry import register_and_promote_if_better
from .tune import run_sweep

log = logging.getLogger("kestrel.training")


def _training_data_window(split) -> str:
    """Human-readable event-time span of the training data (MLflow tag)."""
    return f"{split.train['event_ts'].min()}..{split.test['event_ts'].max()}"


def _log_final_model(booster, sweep, split, golden, config: TrainingConfig) -> str:
    """Log the winning booster + final metrics to a dedicated MLflow run.

    Returns the run_id so the model can be registered from
    ``runs:/{run_id}/model``.
    """
    test_x, test_y = build_feature_matrix(split.test)
    golden_x, golden_y = build_feature_matrix(golden)
    test_metrics = evaluate(booster, test_x, test_y)
    golden_metrics = evaluate(booster, golden_x, golden_y)

    with mlflow.start_run(run_name="final_model") as run:
        mlflow.log_params(sweep.best_config)
        mlflow.log_metric("val_auc_pr", sweep.best_val_auc_pr)
        mlflow.log_metric("test_auc_pr", test_metrics["auc_pr"])
        mlflow.log_metric("test_precision_at_k", test_metrics["precision_at_k"])
        mlflow.log_metric("golden_auc_pr", golden_metrics["auc_pr"])
        mlflow.set_tags(
            {
                "git_commit": config.git_commit,
                "training_data_window": _training_data_window(split),
                "model_type": "xgboost",
                "data_source": config.data_source,
            }
        )
        mlflow.xgboost.log_model(booster, artifact_path="model")
        log.info(
            "final model run %s | test_auc_pr=%.4f golden_auc_pr=%.4f",
            run.info.run_id,
            test_metrics["auc_pr"],
            golden_metrics["auc_pr"],
        )
        return run.info.run_id


def run_training(config: TrainingConfig) -> bool:
    """Execute the full pipeline. Returns True if the model was promoted."""
    mlflow.set_tracking_uri(config.tracking_uri)
    mlflow.set_experiment(config.experiment_name)

    df = load_for_training(config)
    split = chronological_split(df, config.train_frac, config.val_frac)
    log.info(
        "split: train=%d val=%d test=%d", len(split.train), len(split.val), len(split.test)
    )

    # The golden set is the most-recent (test) slice, frozen on first run so the
    # promotion gate judges every future model on identical bytes.
    golden = make_golden_set(split.test, config.golden_set_path)

    ray.init(ignore_reinit_error=True)
    try:
        sweep = run_sweep(split, config)
    finally:
        ray.shutdown()

    run_id = _log_final_model(sweep.booster, sweep, split, golden, config)
    result = register_and_promote_if_better(
        MlflowClient(tracking_uri=config.tracking_uri), run_id, golden, config
    )
    log.info(
        "summary: version=%s promoted=%s challenger_golden=%.4f champion_golden=%.4f",
        result.version,
        result.promoted,
        result.challenger_golden_auc_pr,
        result.champion_golden_auc_pr,
    )

    # Snapshot the drift baseline only when this model becomes the serving
    # champion — the detector compares live traffic against whatever is serving.
    if result.promoted:
        _write_drift_baseline(sweep.booster, golden, result.version, config)

    return result.promoted


def _write_drift_baseline(booster, golden, model_version: str, config: TrainingConfig) -> None:
    """Snapshot the champion's prediction + feature distributions for drift (§10)."""
    import xgboost as xgb

    from .baseline import compute_baseline, write_baseline

    golden_x, _ = build_feature_matrix(golden)
    scores = booster.predict(xgb.DMatrix(golden_x))
    doc = compute_baseline(scores, golden_x, model_version)
    path = write_baseline(doc, config.baseline_path)
    log.info("wrote drift baseline (model v%s) to %s", model_version, path)


def _build_parser() -> argparse.ArgumentParser:
    defaults = config_from_env()
    p = argparse.ArgumentParser(description="Kestrel Phase 3 — XGBoost training")
    p.add_argument("--data-source", default=defaults.data_source)
    p.add_argument("--parquet-path", default=defaults.parquet_path)
    p.add_argument("--golden-set-path", default=defaults.golden_set_path)
    p.add_argument("--tracking-uri", default=defaults.tracking_uri)
    p.add_argument("--experiment-name", default=defaults.experiment_name)
    p.add_argument("--num-samples", type=int, default=defaults.num_samples)
    p.add_argument("--num-workers", type=int, default=defaults.num_workers)
    p.add_argument("--cpus-per-worker", type=int, default=defaults.cpus_per_worker)
    p.add_argument(
        "--max-concurrent-trials", type=int, default=defaults.max_concurrent_trials
    )
    p.add_argument("--git-commit", default=defaults.git_commit)
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def _config_from_args(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        data_source=args.data_source,
        parquet_path=args.parquet_path,
        golden_set_path=args.golden_set_path,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        num_samples=args.num_samples,
        num_workers=args.num_workers,
        cpus_per_worker=args.cpus_per_worker,
        max_concurrent_trials=args.max_concurrent_trials,
        git_commit=args.git_commit,
    )


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
    )
    config = _config_from_args(args)
    promoted = run_training(config)
    # Exit 0 regardless of promotion — a non-promoted challenger is a valid,
    # expected outcome, not a failure. Pipeline errors raise and surface as != 0.
    log.info("training complete (promoted=%s)", promoted)
    return 0


if __name__ == "__main__":
    sys.exit(main())
