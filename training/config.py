"""Training configuration and module-wide constants (plan §8, §11).

Every tunable lives here so no magic numbers leak into the rest of the module
(coding-style rule: no hardcoded values). ``TrainingConfig`` is a frozen
dataclass built from environment variables with CLI overrides, mirroring the
env-then-flag pattern used by ``producer/generator.py``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

# --- MLflow registry contract (plan §8) -------------------------------------
MODEL_NAME = "fraud_detector"
ALIAS_CHAMPION = "champion"
ALIAS_CHALLENGER = "challenger"

# --- Promotion gate thresholds (plan §8, lines 624-656) ---------------------
PROMOTION_MARGIN = 0.01
CONTROL_REGRESSION_TOLERANCE = 0.005

# --- Reproducibility ---------------------------------------------------------
RANDOM_SEED = 42

# --- Chronological split fractions (plan §8, line 586) ----------------------
# Test fraction is the remainder (1 - TRAIN - VAL); never expressed as a third
# literal so the three always sum to 1.0 by construction.
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15

# --- XGBoost / Ray Tune sweep (plan §8, line 587-588) -----------------------
# n_estimators from the plan's search space is realised as the boosting-round
# ceiling; ASHA early-stops weak trials before reaching it.
MAX_BOOST_ROUNDS = 500
EARLY_STOP_ROUNDS = 20
ASHA_GRACE_PERIOD = 20
ASHA_REDUCTION_FACTOR = 3

# Metric reported per boosting round by RayTrainReportCallback for the "valid"
# dataset with eval_metric "aucpr" -> "valid-aucpr". ASHA + best-result both
# key on this. precision@k is computed post-hoc in evaluation.py.
TUNE_METRIC = "valid-aucpr"
TUNE_MODE = "max"
PRECISION_AT_K = 100

# --- Data-source modes (plan §8, "Two Training Modes") ----------------------
DATA_SOURCE_PARQUET = "parquet"  # v0 bootstrap (implemented)
DATA_SOURCE_JOIN = "predictions_labels_join"  # steady-state §10.7 (deferred)
DATA_SOURCES = (DATA_SOURCE_PARQUET, DATA_SOURCE_JOIN)

# --- Defaults (overridable via env / CLI) -----------------------------------
DEFAULT_PARQUET_PATH = "/data/features"
DEFAULT_GOLDEN_SET_PATH = "/data/golden/golden_validation.parquet"
DEFAULT_PREDICTIONS_PATH = "/data/predictions"  # §10.7 join source (predictions dump)
DEFAULT_LABELS_PATH = "/data/labels"  # §10.7 join source (labels dump)
DEFAULT_BASELINE_PATH = "/data/baseline/drift_baseline.json"  # drift baseline snapshot
DEFAULT_TRACKING_URI = "sqlite:////data/mlflow/mlflow.db"
DEFAULT_EXPERIMENT = "kestrel_fraud_v0"
DEFAULT_NUM_SAMPLES = 8
DEFAULT_NUM_WORKERS = 1
DEFAULT_CPUS_PER_WORKER = 1
DEFAULT_MAX_CONCURRENT_TRIALS = 2

# --- Retraining trigger thresholds (plan §10.7) -----------------------------
RETRAIN_MIN_NEW_LABELS = 2000
RETRAIN_MIN_CONTROL_LABELS = 200


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw is not None else default


@dataclass(frozen=True)
class TrainingConfig:
    """Immutable training run configuration.

    Validated in ``__post_init__`` so invalid runs fail fast at the boundary
    rather than deep inside Ray (coding-style rule: validate at boundaries).
    """

    data_source: str = DATA_SOURCE_PARQUET
    parquet_path: str = DEFAULT_PARQUET_PATH
    predictions_path: str = DEFAULT_PREDICTIONS_PATH
    labels_path: str = DEFAULT_LABELS_PATH
    golden_set_path: str = DEFAULT_GOLDEN_SET_PATH
    baseline_path: str = DEFAULT_BASELINE_PATH
    tracking_uri: str = DEFAULT_TRACKING_URI
    experiment_name: str = DEFAULT_EXPERIMENT
    num_samples: int = DEFAULT_NUM_SAMPLES
    num_workers: int = DEFAULT_NUM_WORKERS
    cpus_per_worker: int = DEFAULT_CPUS_PER_WORKER
    max_concurrent_trials: int = DEFAULT_MAX_CONCURRENT_TRIALS
    train_frac: float = TRAIN_FRAC
    val_frac: float = VAL_FRAC
    git_commit: str = "unknown"

    def __post_init__(self) -> None:
        if self.data_source not in DATA_SOURCES:
            raise ValueError(
                f"data_source must be one of {DATA_SOURCES}, got {self.data_source!r}"
            )
        if not 0.0 < self.train_frac < 1.0:
            raise ValueError(f"train_frac must be in (0, 1), got {self.train_frac}")
        if not 0.0 < self.val_frac < 1.0:
            raise ValueError(f"val_frac must be in (0, 1), got {self.val_frac}")
        if self.train_frac + self.val_frac >= 1.0:
            raise ValueError(
                "train_frac + val_frac must be < 1.0 to leave a test slice; "
                f"got {self.train_frac} + {self.val_frac}"
            )
        if self.num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {self.num_samples}")
        if self.num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {self.num_workers}")

    @property
    def test_frac(self) -> float:
        return 1.0 - self.train_frac - self.val_frac


def config_from_env() -> TrainingConfig:
    """Build a config from environment variables (used as CLI defaults)."""
    return TrainingConfig(
        data_source=_env_str("TRAINING_DATA_SOURCE", DATA_SOURCE_PARQUET),
        parquet_path=_env_str("TRAINING_PARQUET_PATH", DEFAULT_PARQUET_PATH),
        predictions_path=_env_str("TRAINING_PREDICTIONS_PATH", DEFAULT_PREDICTIONS_PATH),
        labels_path=_env_str("TRAINING_LABELS_PATH", DEFAULT_LABELS_PATH),
        golden_set_path=_env_str("TRAINING_GOLDEN_SET_PATH", DEFAULT_GOLDEN_SET_PATH),
        baseline_path=_env_str("DRIFT_BASELINE_PATH", DEFAULT_BASELINE_PATH),
        tracking_uri=_env_str("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
        experiment_name=_env_str("MLFLOW_EXPERIMENT", DEFAULT_EXPERIMENT),
        num_samples=_env_int("TRAINING_NUM_SAMPLES", DEFAULT_NUM_SAMPLES),
        num_workers=_env_int("TRAINING_NUM_WORKERS", DEFAULT_NUM_WORKERS),
        cpus_per_worker=_env_int("TRAINING_CPUS_PER_WORKER", DEFAULT_CPUS_PER_WORKER),
        max_concurrent_trials=_env_int(
            "TRAINING_MAX_CONCURRENT_TRIALS", DEFAULT_MAX_CONCURRENT_TRIALS
        ),
        git_commit=_env_str("GIT_COMMIT", "unknown"),
    )
