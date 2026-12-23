"""End-to-end training pipeline for one C-MAPSS subset.

Leakage controls:
  * Train/validation split is by engine id; windows from one engine never
    appear on both sides.
  * The preprocessor (imputation medians, regimes, scalers, dropped features)
    is fitted on training engines only.
  * Test inputs use only cycles up to each engine's last observation; the
    ground-truth RUL file is used for scoring and the backtest, never as input.
  * The champion model is chosen on validation RMSE, not on test results.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from pm_engine.config import Settings, get_settings
from pm_engine.data.loader import add_train_rul, load_subset
from pm_engine.data.preprocessing import CMAPSSPreprocessor, engine_level_split, make_windows
from pm_engine.data.schema import CYCLE_COL, ID_COL, RUL_COL
from pm_engine.eda.analysis import run_eda
from pm_engine.explain.explainers import LightGBMExplainer
from pm_engine.logging_config import get_logger
from pm_engine.models.lgbm_model import LightGBMRUL
from pm_engine.models.lstm_model import LSTMTrainer, set_seed
from pm_engine.models.metrics import regression_metrics
from pm_engine.scheduling.reliability import ResidualModel

log = get_logger(__name__)

ProgressFn = Callable[[str, float], None]


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, default=float))


def run_training(subset: str, settings: Settings | None = None,
                 progress: ProgressFn | None = None) -> dict:
    settings = settings or get_settings()
    report = progress or (lambda stage, frac: None)
    pc = settings.preprocess
    out_dir = settings.paths.subset_artifacts(subset)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    t_start = time.perf_counter()
    set_seed(pc.seed)

    def lap(name: str, t0: float) -> float:
        timings[name] = round(time.perf_counter() - t0, 2)
        return time.perf_counter()

    # ------------------------------------------------------------ data
    report("loading and validating data", 0.02)
    t = time.perf_counter()
    data = load_subset(settings.paths.raw_dir, subset, strict=True)
    train_full = add_train_rul(data.train, pc.rul_cap)
    train_units, val_units = engine_level_split(train_full[ID_COL].unique(), pc.validation_fraction, pc.seed)
    tr_raw = train_full[train_full[ID_COL].isin(train_units)]
    va_raw = train_full[train_full[ID_COL].isin(val_units)]
    t = lap("load_validate", t)

    report("fitting preprocessor", 0.08)
    pre = CMAPSSPreprocessor(pc.constant_std_threshold, pc.max_operating_regimes, pc.seed).fit(tr_raw)
    tr = pre.transform(tr_raw, record_imputation=True)
    va = pre.transform(va_raw)
    te = pre.transform(data.test)
    pre.save(out_dir / "preprocessor.joblib")
    feats = pre.feature_cols
    t = lap("preprocess", t)

    report("exploratory data analysis", 0.12)
    eda = run_eda(data, pre, seed=pc.seed)
    _dump(out_dir / "eda.json", eda)
    t = lap("eda", t)

    # ------------------------------------------------------------ LightGBM
    report("training LightGBM baseline", 0.18)
    lgbm = LightGBMRUL(settings.lgbm, feats, pc.rul_cap, pc.seed).fit(tr, RUL_COL, va)
    lgbm.save(out_dir / "lgbm")
    t = lap("train_lightgbm", t)

    # ------------------------------------------------------------ LSTM
    report("training LSTM", 0.35)
    L = pc.sequence_length
    X_tr, y_tr, _, _ = make_windows(tr, feats, L)
    X_va, y_va, u_va, c_va = make_windows(va, feats, L)
    lstm = LSTMTrainer(settings.lstm, len(feats), L, pc.rul_cap, pc.seed, out_dir / "lstm")
    lstm.fit(X_tr, y_tr, X_va, y_va)
    lstm.save(out_dir / "lstm")
    t = lap("train_lstm", t)

    # ------------------------------------------------------------ evaluation
    report("evaluating models", 0.85)
    # Validation: identical (unit, cycle) samples for both models.
    va_pred_lgbm_all, va_feats = lgbm.predict(va)
    key = pd.MultiIndex.from_arrays([va_feats[ID_COL], va_feats[CYCLE_COL]])
    lgbm_lookup = pd.Series(va_pred_lgbm_all, index=key)
    va_pred_lgbm = lgbm_lookup.loc[list(zip(u_va, c_va))].to_numpy()
    va_pred_lstm = lstm.predict(X_va)

    # Test: final observed cycle of each engine.
    X_te, _, u_te, c_te = make_windows(te, feats, L, target_col=None, last_only=True)
    te_pred_lstm = lstm.predict(X_te)
    _, te_feats = lgbm.predict(te)
    last_rows = te_feats.groupby(ID_COL).tail(1).set_index(ID_COL).loc[u_te]
    te_pred_lgbm = lgbm.predict_frame(last_rows.reset_index())
    true_raw = data.test_rul.loc[u_te].to_numpy(dtype=float)
    true_capped = np.minimum(true_raw, pc.rul_cap) if pc.rul_cap else true_raw

    metrics = {
        "validation": {
            "lightgbm": regression_metrics(y_va, va_pred_lgbm),
            "lstm": regression_metrics(y_va, va_pred_lstm),
            "n_engines": int(len(val_units)),
        },
        "test": {
            "lightgbm": regression_metrics(true_raw, te_pred_lgbm),
            "lstm": regression_metrics(true_raw, te_pred_lstm),
            "n_engines": int(len(u_te)),
        },
        "test_capped_truth": {
            "lightgbm": regression_metrics(true_capped, te_pred_lgbm),
            "lstm": regression_metrics(true_capped, te_pred_lstm),
        },
    }
    champion = min(("lightgbm", "lstm"), key=lambda m: metrics["validation"][m]["rmse"])
    metrics["champion"] = champion
    metrics["champion_rule"] = "lowest validation RMSE (test set not used for selection)"
    _dump(out_dir / "metrics.json", metrics)

    residuals = {
        "lightgbm": ResidualModel.fit(va_pred_lgbm, y_va, seed=pc.seed),
        "lstm": ResidualModel.fit(va_pred_lstm, y_va, seed=pc.seed),
    }
    _dump(out_dir / "residuals.json", {k: v.to_dict() for k, v in residuals.items()})

    rng = np.random.default_rng(pc.seed)
    idx = rng.choice(len(y_va), size=min(1500, len(y_va)), replace=False)
    _dump(out_dir / "validation_samples.json", {
        "unit": u_va[idx].tolist(), "cycle": c_va[idx].tolist(), "true": y_va[idx].tolist(),
        "lightgbm": va_pred_lgbm[idx].round(3).tolist(), "lstm": va_pred_lstm[idx].round(3).tolist(),
    })

    predictions = [
        {"unit": int(u), "last_cycle": int(c), "true_rul": float(tr_), "lightgbm": float(pl),
         "lstm": float(ps)}
        for u, c, tr_, pl, ps in zip(u_te, c_te, true_raw, te_pred_lgbm, te_pred_lstm)
    ]
    _dump(out_dir / "test_predictions.json", predictions)

    lifetimes = data.train.groupby(ID_COL)[CYCLE_COL].max()
    _dump(out_dir / "lifetimes.json", {"unit": lifetimes.index.tolist(), "life": lifetimes.tolist()})
    t = lap("evaluate", t)

    # ------------------------------------------------------------ explainability
    report("computing SHAP explanations", 0.92)
    explainer = LightGBMExplainer(lgbm.model.booster_, lgbm.feature_names)
    sample = va_feats.sample(n=min(2000, len(va_feats)), random_state=pc.seed)
    _dump(out_dir / "shap_global.json", explainer.global_importance(sample))
    t = lap("shap", t)

    meta = {
        "subset": subset,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "config": {
            "preprocess": asdict(pc),
            "lstm": asdict(settings.lstm),
            "lightgbm": asdict(settings.lgbm),
        },
        "preprocessor": pre.describe(),
        "split": {"train_units": train_units.tolist(), "val_units": val_units.tolist()},
        "windows": {"train": int(len(X_tr)), "val": int(len(X_va)), "test": int(len(X_te))},
        "lstm": {"best_epoch": lstm.best_epoch, "epochs_run": len(lstm.history["val_loss"]),
                 "history": lstm.history, "device": str(lstm.device)},
        "lightgbm": {"best_iteration": lgbm.best_iteration, "n_features": len(lgbm.feature_names),
                     "history": {k: v[::10] for k, v in lgbm.history.items()}},
        "data_quality": {k: r.to_dict() for k, r in data.reports.items()},
        "timings_s": {**timings, "total": round(time.perf_counter() - t_start, 2)},
        "metrics": metrics,
    }
    _dump(out_dir / "run_meta.json", meta)
    report("done", 1.0)
    log.info("training complete", extra={"subset": subset, "champion": champion,
                                         "test_rmse_lgbm": metrics["test"]["lightgbm"]["rmse"],
                                         "test_rmse_lstm": metrics["test"]["lstm"]["rmse"]})
    return meta
