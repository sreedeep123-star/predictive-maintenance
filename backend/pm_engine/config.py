"""Central configuration, driven by environment variables.

Every tunable used by the pipeline lives here so experiments are reproducible
and the API, CLI and Airflow DAG all share the same defaults.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _env_path(name: str, default: Path) -> Path:
    return Path(os.getenv(name, str(default))).resolve()


@dataclass(frozen=True)
class Paths:
    data_dir: Path = field(default_factory=lambda: _env_path("PM_DATA_DIR", BACKEND_ROOT / "data"))
    artifacts_dir: Path = field(
        default_factory=lambda: _env_path("PM_ARTIFACTS_DIR", BACKEND_ROOT / "artifacts")
    )

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    def subset_artifacts(self, subset: str) -> Path:
        return self.artifacts_dir / subset

    def ensure(self) -> None:
        for p in (self.raw_dir, self.uploads_dir, self.artifacts_dir):
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class PreprocessConfig:
    sequence_length: int = field(default_factory=lambda: _env_int("PM_SEQUENCE_LENGTH", 30))
    rul_cap: int | None = field(
        default_factory=lambda: (_env_int("PM_RUL_CAP", 125) or None)
    )
    # Features whose std across the training set falls below this are dropped.
    constant_std_threshold: float = 1e-4
    # Number of KMeans clusters used to detect operating regimes (FD002/FD004 have 6).
    max_operating_regimes: int = 6
    validation_fraction: float = field(default_factory=lambda: _env_float("PM_VAL_FRACTION", 0.2))
    seed: int = field(default_factory=lambda: _env_int("PM_SEED", 42))


@dataclass(frozen=True)
class LSTMConfig:
    hidden_size: int = field(default_factory=lambda: _env_int("PM_LSTM_HIDDEN", 64))
    num_layers: int = field(default_factory=lambda: _env_int("PM_LSTM_LAYERS", 2))
    dropout: float = field(default_factory=lambda: _env_float("PM_LSTM_DROPOUT", 0.2))
    learning_rate: float = field(default_factory=lambda: _env_float("PM_LSTM_LR", 1e-3))
    weight_decay: float = 1e-4
    batch_size: int = field(default_factory=lambda: _env_int("PM_LSTM_BATCH", 256))
    max_epochs: int = field(default_factory=lambda: _env_int("PM_LSTM_EPOCHS", 60))
    patience: int = field(default_factory=lambda: _env_int("PM_LSTM_PATIENCE", 8))
    # Huber loss is robust to the label noise introduced by piecewise-linear RUL targets.
    huber_delta: float = 10.0
    grad_clip: float = 1.0


@dataclass(frozen=True)
class LightGBMConfig:
    n_estimators: int = field(default_factory=lambda: _env_int("PM_LGBM_ESTIMATORS", 1500))
    learning_rate: float = 0.03
    num_leaves: int = 31
    min_child_samples: int = 40
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 100
    rolling_windows: tuple[int, ...] = (5, 10, 20)
    lags: tuple[int, ...] = (1, 3, 5)


@dataclass(frozen=True)
class CostConfig:
    """Default economic parameters (currency units are arbitrary but consistent)."""

    preventive_cost: float = field(default_factory=lambda: _env_float("PM_COST_PREVENTIVE", 20_000))
    failure_cost: float = field(default_factory=lambda: _env_float("PM_COST_FAILURE", 120_000))
    downtime_cost_per_cycle: float = field(
        default_factory=lambda: _env_float("PM_COST_DOWNTIME_PER_CYCLE", 5_000)
    )
    planned_downtime_cycles: float = 2.0
    unplanned_downtime_cycles: float = 10.0
    inspection_cost: float = field(default_factory=lambda: _env_float("PM_COST_INSPECTION", 1_500))
    inspection_interval_cycles: int = 20
    # 0 = auto: 5% of the fleet per period (see auto_capacity).
    max_maintenance_per_period: int = field(default_factory=lambda: _env_int("PM_MAX_MAINT_PER_PERIOD", 0))
    period_length_cycles: int = 5
    planning_horizon_cycles: int = 150


@dataclass(frozen=True)
class Settings:
    paths: Paths = field(default_factory=Paths)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    lgbm: LightGBMConfig = field(default_factory=LightGBMConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    database_url: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", f"sqlite:///{(BACKEND_ROOT / 'pm_engine.db').as_posix()}"
        )
    )
    log_level: str = field(default_factory=lambda: os.getenv("PM_LOG_LEVEL", "INFO"))
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            o.strip()
            for o in os.getenv(
                "PM_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080"
            ).split(",")
            if o.strip()
        )
    )


SUBSETS = ("FD001", "FD002", "FD003", "FD004")


def get_settings() -> Settings:
    return Settings()
