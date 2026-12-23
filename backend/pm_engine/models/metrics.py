"""Regression metrics, including the PHM08 / NASA asymmetric scoring function.

NASA score (Saxena et al., 2008), with d = predicted_RUL - actual_RUL:
    s(d) = exp(-d / 13) - 1   if d < 0   (early prediction)
    s(d) = exp( d / 10) - 1   if d >= 0  (late prediction)
    S    = sum_i s(d_i)

Overestimating RUL (d > 0) means the engine is believed healthier than it is,
so maintenance is scheduled after the failure would occur. The smaller divisor
(10 vs 13) makes late predictions grow exponentially faster: a 20-cycle late
prediction costs e^2 - 1 = 6.39, while a 20-cycle early one costs only
e^(20/13) - 1 = 3.66. Lower is better; a perfect model scores 0.
"""

from __future__ import annotations

import numpy as np


def nasa_score_terms(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(nasa_score_terms(y_true, y_pred).sum())


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same shape")
    err = y_pred - y_true
    ss_res = float((err**2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    score = nasa_score(y_true, y_pred)
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "nasa_score": score,
        "nasa_score_mean": score / y_true.size,
        "mean_error": float(err.mean()),
        "late_fraction": float((err > 0).mean()),
        "n": int(y_true.size),
    }
