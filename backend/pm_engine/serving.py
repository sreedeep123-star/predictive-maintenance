"""Inference-time access to trained artifacts for one subset.

Everything returned here is computed from persisted models and the real
dataset; nothing is synthesised for display.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict

import numpy as np
import pandas as pd

from pm_engine.config import Settings, get_settings
from pm_engine.data.loader import load_subset
from pm_engine.data.preprocessing import CMAPSSPreprocessor, make_windows
from pm_engine.data.schema import ALL_COLS, CYCLE_COL, ID_COL, SENSOR_DESCRIPTIONS
from pm_engine.data.validation import DataValidationError, validate_sensor_table
from pm_engine.explain.explainers import LightGBMExplainer, integrated_gradients, summarize_ig
from pm_engine.models.lgbm_model import LightGBMRUL
from pm_engine.models.lstm_model import LSTMTrainer
from pm_engine.scheduling.cost_model import CostParams, age_replacement_policy
from pm_engine.scheduling.optimizer import EngineInput, ScheduleConstraints, optimize_schedule
from pm_engine.scheduling.reliability import ResidualModel, risk_level, risk_summary
from pm_engine.scheduling.savings import backtest, expected_comparison

MODELS = ("lightgbm", "lstm")


class ArtifactsNotFound(FileNotFoundError):
    pass


class SubsetService:
    def __init__(self, subset: str, settings: Settings):
        self.subset = subset
        self.settings = settings
        self.dir = settings.paths.subset_artifacts(subset)
        if not (self.dir / "run_meta.json").exists():
            raise ArtifactsNotFound(f"No trained models for {subset}. Train it first.")
        self.mtime = (self.dir / "run_meta.json").stat().st_mtime
        rd = lambda name: json.loads((self.dir / name).read_text())  # noqa: E731
        self.meta = rd("run_meta.json")
        self.metrics = rd("metrics.json")
        self.eda = rd("eda.json")
        self.shap_global = rd("shap_global.json")
        self.validation_samples = rd("validation_samples.json")
        self.predictions = {p["unit"]: p for p in rd("test_predictions.json")}
        self.lifetimes = np.asarray(rd("lifetimes.json")["life"], dtype=float)
        self.residuals = {k: ResidualModel.from_dict(v) for k, v in rd("residuals.json").items()}
        self.pre = CMAPSSPreprocessor.load(self.dir / "preprocessor.joblib")
        self.lgbm = LightGBMRUL.load(self.dir / "lgbm")
        self.lstm = LSTMTrainer.load(self.dir / "lstm")
        self.seq_len = self.lstm.seq_len
        self.champion = self.metrics["champion"]
        self._explainer: LightGBMExplainer | None = None

        data = load_subset(settings.paths.raw_dir, subset, strict=True)
        self.test_raw = data.test
        self.test_norm = self.pre.transform(data.test)
        self.test_feats, _ = self.lgbm.featurize(self.test_norm)

    @property
    def explainer(self) -> LightGBMExplainer:
        if self._explainer is None:
            self._explainer = LightGBMExplainer(self.lgbm.model.booster_, self.lgbm.feature_names)
        return self._explainer

    def resolve_model(self, model: str | None) -> str:
        m = model or self.champion
        if m not in MODELS:
            raise ValueError(f"model must be one of {MODELS}")
        return m

    # ----------------------------------------------------------------- fleet
    def fleet(self, model: str | None = None) -> list[dict]:
        m = self.resolve_model(model)
        out = []
        for unit, p in sorted(self.predictions.items()):
            samples = self.residuals[m].life_samples(p[m])
            risk = risk_summary(samples)
            out.append({
                "unit": unit,
                "last_cycle": p["last_cycle"],
                "predicted_rul": p[m],
                "predictions": {k: p[k] for k in MODELS},
                "true_rul": p["true_rul"],
                "risk": risk,
                "risk_level": risk_level(risk["failure_prob"]["30"]),
            })
        return out

    # ------------------------------------------------------------ unit detail
    def unit_detail(self, unit: int, model: str | None = None) -> dict:
        if unit not in self.predictions:
            raise KeyError(f"unit {unit} not in {self.subset} test set")
        m = self.resolve_model(model)
        p = self.predictions[unit]
        raw = self.test_raw[self.test_raw[ID_COL] == unit]
        norm = self.test_norm[self.test_norm[ID_COL] == unit]
        feats = self.pre.feature_cols

        samples = self.residuals[m].life_samples(p[m])
        horizon = np.arange(0, 151)
        cdf = (samples[:, None] < horizon[None, :]).mean(axis=0)

        last = self.test_feats[self.test_feats[ID_COL] == unit].tail(1)
        shap_local = self.explainer.local(last)

        X, _, _, _ = make_windows(norm, feats, self.seq_len, target_col=None, last_only=True)
        ig = summarize_ig(
            integrated_gradients(self.lstm.model, X[0], self.lstm.device, self.lstm.target_scale),
            feats,
        )
        risk = risk_summary(samples)
        return {
            "unit": unit,
            "subset": self.subset,
            "model": m,
            "last_cycle": p["last_cycle"],
            "true_rul": p["true_rul"],
            "predictions": {k: p[k] for k in MODELS},
            "predicted_rul": p[m],
            "risk": risk,
            "risk_level": risk_level(risk["failure_prob"]["30"]),
            "failure_cdf": {"cycles": horizon[::2].tolist(), "prob": cdf[::2].round(4).tolist()},
            "sensors": {
                "cycle": raw[CYCLE_COL].tolist(),
                "raw": {c: raw[c].round(4).tolist() for c in feats},
                "normalized": {c: norm[c].round(4).tolist() for c in feats},
                "descriptions": {c: SENSOR_DESCRIPTIONS[c] for c in feats},
            },
            "explanations": {"lightgbm_shap": shap_local, "lstm_integrated_gradients": ig},
        }

    # ------------------------------------------------------- ad-hoc prediction
    def predict_records(self, records: list[list[float]] | pd.DataFrame) -> dict:
        """Predict RUL for engines supplied as raw C-MAPSS rows (26 columns)."""
        raw = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
        df, report = validate_sensor_table(raw.astype(str), "test", None)
        if not report.is_valid:
            raise DataValidationError(report)
        norm = self.pre.transform(df)
        X, _, units, cycles = make_windows(norm, self.pre.feature_cols, self.seq_len,
                                           target_col=None, last_only=True)
        pred_lstm = self.lstm.predict(X)
        feats, _ = self.lgbm.featurize(norm)
        last = feats.groupby(ID_COL).tail(1).set_index(ID_COL).loc[units].reset_index()
        pred_lgbm = self.lgbm.predict_frame(last)
        out = []
        for u, c, pl, ps in zip(units, cycles, pred_lgbm, pred_lstm):
            preds = {"lightgbm": float(pl), "lstm": float(ps)}
            risk = risk_summary(self.residuals[self.champion].life_samples(preds[self.champion]))
            out.append({"unit": int(u), "last_cycle": int(c), "predictions": preds,
                        "predicted_rul": preds[self.champion], "risk": risk,
                        "risk_level": risk_level(risk["failure_prob"]["30"])})
        return {"champion": self.champion, "engines": out,
                "data_quality": report.to_dict()}

    # ------------------------------------------------------------- scheduling
    def schedule(self, params: CostParams, constraints: ScheduleConstraints,
                 model: str | None = None) -> dict:
        m = self.resolve_model(model)
        params.validate()
        age_policy = age_replacement_policy(self.lifetimes, params)
        engines = [
            EngineInput(unit=u, predicted_rul=p[m], current_cycle=p["last_cycle"], true_rul=p["true_rul"])
            for u, p in sorted(self.predictions.items())
        ]
        result = optimize_schedule(engines, self.residuals[m], params, constraints,
                                   g_star=age_policy["optimal_cost_rate"])
        samples = {e.unit: self.residuals[m].life_samples(e.predicted_rul) for e in engines}
        result.update({
            "subset": self.subset,
            "model": m,
            "cost_params": params.to_dict(),
            "constraints": asdict(constraints),
            "age_replacement": age_policy,
            "expected": expected_comparison(result["plans"], samples, age_policy["optimal_age"], params,
                                            constraints.planning_horizon_cycles),
            "backtest": backtest(result["plans"], age_policy["optimal_age"], params,
                                 constraints.planning_horizon_cycles),
        })
        return result


class Registry:
    """Process-wide cache of loaded subsets, refreshed when artifacts change."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._cache: dict[str, SubsetService] = {}
        self._lock = threading.Lock()

    def get(self, subset: str) -> SubsetService:
        meta = self.settings.paths.subset_artifacts(subset) / "run_meta.json"
        with self._lock:
            svc = self._cache.get(subset)
            if svc is None or not meta.exists() or meta.stat().st_mtime != svc.mtime:
                svc = SubsetService(subset, self.settings)
                self._cache[subset] = svc
            return svc

    def is_trained(self, subset: str) -> bool:
        return (self.settings.paths.subset_artifacts(subset) / "run_meta.json").exists()

    def invalidate(self, subset: str) -> None:
        with self._lock:
            self._cache.pop(subset, None)


def records_from_text(text: str) -> pd.DataFrame:
    rows = [line.split() for line in text.strip().splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    if df.shape[1] != len(ALL_COLS):
        raise ValueError(f"Expected {len(ALL_COLS)} whitespace-separated columns per row, got {df.shape[1]}.")
    return df
