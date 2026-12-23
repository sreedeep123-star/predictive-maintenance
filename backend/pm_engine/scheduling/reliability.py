"""Turn point RUL predictions into failure-time distributions.

A point prediction says nothing about risk. We calibrate uncertainty
empirically: on held-out validation engines we collect residuals
e = true_RUL - predicted_RUL, grouped into bins of predicted RUL (errors are
heteroscedastic: larger when the engine still looks healthy). For a new
prediction p, the true remaining life is modelled by the samples
T_j = max(p + e_j, 0) drawn from the matching bin.

Because training labels are capped, validation "true" RUL is also capped, so
for engines predicted near the cap the distribution understates how long they
might really last. That bias makes the risk estimates conservative.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ResidualModel:
    bin_edges: list[float] = field(default_factory=list)
    residuals: list[list[float]] = field(default_factory=list)
    max_per_bin: int = 2000

    @classmethod
    def fit(cls, y_pred: np.ndarray, y_true: np.ndarray, n_bins: int = 8,
            min_per_bin: int = 150, seed: int = 0, max_per_bin: int = 2000) -> "ResidualModel":
        y_pred = np.asarray(y_pred, dtype=float)
        resid = np.asarray(y_true, dtype=float) - y_pred
        n_bins = max(1, min(n_bins, len(y_pred) // max(min_per_bin, 1)))
        edges = np.unique(np.quantile(y_pred, np.linspace(0, 1, n_bins + 1)))
        if len(edges) < 2:
            edges = np.array([y_pred.min(), y_pred.max() + 1e-9])
        edges[0], edges[-1] = -np.inf, np.inf
        rng = np.random.default_rng(seed)
        idx = np.clip(np.searchsorted(edges, y_pred, side="right") - 1, 0, len(edges) - 2)
        bins = []
        for b in range(len(edges) - 1):
            r = resid[idx == b]
            if len(r) > max_per_bin:
                r = rng.choice(r, max_per_bin, replace=False)
            bins.append(np.sort(r).tolist())
        return cls(edges.tolist(), bins, max_per_bin)

    def residuals_for(self, pred: float) -> np.ndarray:
        edges = np.asarray(self.bin_edges)
        b = int(np.clip(np.searchsorted(edges, pred, side="right") - 1, 0, len(self.residuals) - 1))
        r = np.asarray(self.residuals[b])
        if r.size == 0:  # fall back to all residuals
            r = np.concatenate([np.asarray(x) for x in self.residuals if x])
        return r

    def life_samples(self, pred: float) -> np.ndarray:
        return np.maximum(pred + self.residuals_for(pred), 0.0)

    def summary(self) -> list[dict]:
        out = []
        for i, r in enumerate(self.residuals):
            r = np.asarray(r)
            out.append({
                "bin": i,
                "pred_low": None if np.isinf(self.bin_edges[i]) else self.bin_edges[i],
                "pred_high": None if np.isinf(self.bin_edges[i + 1]) else self.bin_edges[i + 1],
                "n": int(r.size),
                "mean_residual": float(r.mean()) if r.size else None,
                "std_residual": float(r.std()) if r.size else None,
                "p05": float(np.quantile(r, 0.05)) if r.size else None,
                "p95": float(np.quantile(r, 0.95)) if r.size else None,
            })
        return out

    def to_dict(self) -> dict:
        return {"bin_edges": [float(e) if np.isfinite(e) else ("-inf" if e < 0 else "inf")
                              for e in self.bin_edges],
                "residuals": self.residuals, "max_per_bin": self.max_per_bin}

    @classmethod
    def from_dict(cls, d: dict) -> "ResidualModel":
        edges = [float(e) for e in d["bin_edges"]]
        return cls(edges, d["residuals"], d.get("max_per_bin", 2000))


def risk_summary(samples: np.ndarray, horizons: tuple[int, ...] = (10, 20, 30, 50)) -> dict:
    """Failure probabilities and safe-operating limits from life samples."""
    return {
        "failure_prob": {str(h): float((samples < h).mean()) for h in horizons},
        "rul_p05": float(np.quantile(samples, 0.05)),
        "rul_p50": float(np.quantile(samples, 0.50)),
        "rul_p95": float(np.quantile(samples, 0.95)),
        # Cycles the unit can run while keeping failure probability <= 5%.
        "safe_operating_cycles": float(np.floor(np.quantile(samples, 0.05))),
    }


def risk_level(p_fail_30: float) -> str:
    if p_fail_30 >= 0.5:
        return "critical"
    if p_fail_30 >= 0.2:
        return "high"
    if p_fail_30 >= 0.05:
        return "medium"
    return "low"
