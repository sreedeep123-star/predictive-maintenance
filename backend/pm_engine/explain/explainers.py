"""Explainability for both models.

LightGBM: exact TreeSHAP values. Engineered features (rolling means, lags,
slopes...) are summed back onto their source sensor; SHAP values are additive,
so the per-sensor totals still satisfy base_value + sum(contributions) = prediction.

LSTM: Integrated Gradients (Sundararajan et al., 2017) against an all-zeros
baseline, which in z-scored space is the "average healthy-to-failing engine"
reading. Attributions are additive along the same completeness axiom and give
a time x sensor map showing *when* in the window each sensor mattered.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
import torch

from pm_engine.data.schema import SENSOR_DESCRIPTIONS
from pm_engine.features.engineering import base_feature


class LightGBMExplainer:
    def __init__(self, booster, feature_names: list[str]):
        self.feature_names = feature_names
        self.explainer = shap.TreeExplainer(booster)
        self.groups = [base_feature(f) for f in feature_names]

    def shap_values(self, X: pd.DataFrame) -> tuple[np.ndarray, float]:
        vals = self.explainer.shap_values(X[self.feature_names])
        base = float(np.ravel(self.explainer.expected_value)[0])
        return np.asarray(vals), base

    def _grouped(self, vals: np.ndarray) -> pd.DataFrame:
        df = pd.DataFrame(vals, columns=self.feature_names)
        return df.T.groupby(self.groups, sort=False).sum().T

    def global_importance(self, X: pd.DataFrame, top_k: int = 25) -> dict:
        vals, base = self.shap_values(X)
        grouped = self._grouped(vals)
        by_sensor = grouped.abs().mean().sort_values(ascending=False)
        by_feature = pd.Series(np.abs(vals).mean(axis=0), index=self.feature_names).sort_values(ascending=False)
        return {
            "method": "TreeSHAP (mean |SHAP| over evaluated samples)",
            "base_value": base,
            "n_samples": int(len(X)),
            "by_sensor": [
                {"feature": k, "importance": float(v), "description": SENSOR_DESCRIPTIONS.get(k, k)}
                for k, v in by_sensor.items()
            ],
            "by_feature": [
                {"feature": k, "importance": float(v)} for k, v in by_feature.head(top_k).items()
            ],
        }

    def local(self, row: pd.DataFrame, top_k: int = 10) -> dict:
        vals, base = self.shap_values(row)
        grouped = self._grouped(vals).iloc[0]
        order = grouped.abs().sort_values(ascending=False).index
        feat = pd.Series(vals[0], index=self.feature_names)
        top_feats = feat.abs().sort_values(ascending=False).head(top_k).index
        return {
            "method": "TreeSHAP",
            "base_value": base,
            "prediction": float(base + vals[0].sum()),
            "by_sensor": [
                {
                    "feature": k,
                    "contribution": float(grouped[k]),
                    "description": SENSOR_DESCRIPTIONS.get(k, k),
                }
                for k in order
            ],
            "top_features": [
                {"feature": k, "contribution": float(feat[k]), "value": float(row[k].iloc[0])}
                for k in top_feats
            ],
        }


def integrated_gradients(
    model: torch.nn.Module,
    x: np.ndarray,
    device: torch.device,
    target_scale: float,
    steps: int = 64,
    baseline: np.ndarray | None = None,
) -> dict:
    """IG attributions for a single window ``x`` of shape (seq_len, n_features)."""
    model.eval()
    xt = torch.from_numpy(x).float().to(device)
    bt = torch.zeros_like(xt) if baseline is None else torch.from_numpy(baseline).float().to(device)
    alphas = torch.linspace(0.0, 1.0, steps + 1, device=device)[1:].view(-1, 1, 1)
    path = (bt + alphas * (xt - bt)).requires_grad_(True)
    # cuDNN RNN backward requires train mode; dropout layers are deterministic in eval,
    # so we toggle only the LSTM module's flag on GPU.
    lstm = getattr(model, "lstm", None)
    if device.type == "cuda" and lstm is not None:
        lstm.train()
    out = model(path).sum()
    grads = torch.autograd.grad(out, path)[0]
    if lstm is not None:
        lstm.eval()
    attr = ((xt - bt) * grads.mean(dim=0)).detach().cpu().numpy() * target_scale
    with torch.no_grad():
        f_x = float(model(xt.unsqueeze(0)).item() * target_scale)
        f_b = float(model(bt.unsqueeze(0)).item() * target_scale)
    return {
        "attributions": attr,  # (seq_len, n_features), in RUL cycles
        "prediction": f_x,
        "baseline_prediction": f_b,
        "completeness_gap": float(f_x - f_b - attr.sum()),
    }


def summarize_ig(result: dict, feature_cols: list[str]) -> dict:
    attr = result["attributions"]
    per_sensor = attr.sum(axis=0)
    order = np.argsort(-np.abs(per_sensor))
    return {
        "method": "Integrated Gradients (64 steps, zero baseline in normalised space)",
        "prediction": result["prediction"],
        "baseline_prediction": result["baseline_prediction"],
        "completeness_gap": result["completeness_gap"],
        "by_sensor": [
            {
                "feature": feature_cols[i],
                "contribution": float(per_sensor[i]),
                "description": SENSOR_DESCRIPTIONS.get(feature_cols[i], feature_cols[i]),
            }
            for i in order
        ],
        "time_attribution": attr.sum(axis=1).tolist(),
        "heatmap": {"sensors": feature_cols, "values": attr.T.round(4).tolist()},
    }
