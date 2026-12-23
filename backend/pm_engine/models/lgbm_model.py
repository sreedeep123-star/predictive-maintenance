"""LightGBM feature-based RUL regressor (baseline)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from pm_engine.config import LightGBMConfig
from pm_engine.features.engineering import build_tabular_features
from pm_engine.logging_config import get_logger

log = get_logger(__name__)


class LightGBMRUL:
    def __init__(self, config: LightGBMConfig, sensor_cols: list[str], rul_cap: float | None, seed: int):
        self.config = config
        self.sensor_cols = sensor_cols
        self.rul_cap = rul_cap
        self.seed = seed
        self.model: lgb.LGBMRegressor | None = None
        self.feature_names: list[str] = []
        self.best_iteration: int | None = None
        self.history: dict[str, list[float]] = {}

    def featurize(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        return build_tabular_features(
            df, self.sensor_cols, self.config.rolling_windows, self.config.lags
        )

    def fit(self, train_df: pd.DataFrame, y_col: str, val_df: pd.DataFrame) -> "LightGBMRUL":
        tr, names = self.featurize(train_df)
        va, _ = self.featurize(val_df)
        self.feature_names = names
        c = self.config
        self.model = lgb.LGBMRegressor(
            n_estimators=c.n_estimators,
            learning_rate=c.learning_rate,
            num_leaves=c.num_leaves,
            min_child_samples=c.min_child_samples,
            subsample=c.subsample,
            subsample_freq=1,
            colsample_bytree=c.colsample_bytree,
            reg_lambda=c.reg_lambda,
            objective="huber",
            alpha=10.0,
            random_state=self.seed,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
        evals: dict = {}
        self.model.fit(
            tr[names],
            tr[y_col],
            eval_set=[(tr[names], tr[y_col]), (va[names], va[y_col])],
            eval_names=["train", "val"],
            eval_metric="rmse",
            callbacks=[
                lgb.early_stopping(c.early_stopping_rounds, verbose=False),
                lgb.record_evaluation(evals),
            ],
        )
        self.best_iteration = int(self.model.best_iteration_ or c.n_estimators)
        self.history = {
            "train_rmse": [float(v) for v in evals["train"]["rmse"]],
            "val_rmse": [float(v) for v in evals["val"]["rmse"]],
        }
        log.info("lightgbm trained", extra={"best_iteration": self.best_iteration,
                                            "n_features": len(names)})
        return self

    def predict_frame(self, featurized: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("model not fitted")
        pred = self.model.predict(featurized[self.feature_names], num_iteration=self.best_iteration)
        upper = self.rul_cap if self.rul_cap is not None else None
        return np.clip(pred, 0, upper)

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
        feats, _ = self.featurize(df)
        return self.predict_frame(feats), feats

    # ------------------------------------------------------------ persistence
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.model.booster_.save_model(str(directory / "lgbm_model.txt"), num_iteration=self.best_iteration)
        meta = {
            "config": asdict(self.config),
            "sensor_cols": self.sensor_cols,
            "feature_names": self.feature_names,
            "rul_cap": self.rul_cap,
            "seed": self.seed,
            "best_iteration": self.best_iteration,
            "history": self.history,
        }
        (directory / "lgbm_meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory: Path) -> "LightGBMRUL":
        meta = json.loads((directory / "lgbm_meta.json").read_text())
        cfg = meta["config"]
        cfg["rolling_windows"] = tuple(cfg["rolling_windows"])
        cfg["lags"] = tuple(cfg["lags"])
        obj = cls(LightGBMConfig(**cfg), meta["sensor_cols"], meta["rul_cap"], meta["seed"])
        booster = lgb.Booster(model_file=str(directory / "lgbm_model.txt"))
        obj.model = _BoosterAdapter(booster)
        obj.feature_names = meta["feature_names"]
        obj.best_iteration = None  # saved model is already truncated
        obj.history = meta["history"]
        return obj


class _BoosterAdapter:
    """Minimal sklearn-like facade over a loaded Booster."""

    def __init__(self, booster: lgb.Booster):
        self.booster_ = booster

    def predict(self, X, num_iteration=None):
        return self.booster_.predict(X, num_iteration=num_iteration)
