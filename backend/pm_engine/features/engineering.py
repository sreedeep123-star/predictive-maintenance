"""Causal tabular features for the gradient-boosting baseline.

All features at cycle t use only observations at cycles <= t of the same unit,
so they are valid at inference time and cannot leak future information.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pm_engine.data.schema import CYCLE_COL, ID_COL, SETTING_COLS


def build_tabular_features(
    df: pd.DataFrame,
    sensor_cols: list[str],
    rolling_windows: tuple[int, ...] = (5, 10, 20),
    lags: tuple[int, ...] = (1, 3, 5),
    include_settings: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Return (frame with features appended, ordered feature names)."""
    df = df.sort_values([ID_COL, CYCLE_COL]).reset_index(drop=True)
    g = df.groupby(ID_COL, sort=False)[sensor_cols]
    parts: list[pd.DataFrame] = []
    for w in rolling_windows:
        roll = g.rolling(w, min_periods=1)
        parts.append(roll.mean().reset_index(level=0, drop=True).add_suffix(f"__mean{w}"))
        parts.append(
            g.rolling(w, min_periods=2).std().reset_index(level=0, drop=True).fillna(0.0)
            .add_suffix(f"__std{w}")
        )

    # Rolling OLS slope against a per-unit time index: cov(x, t) / var(t).
    w = max(rolling_windows)
    t = df.groupby(ID_COL, sort=False).cumcount().astype(float)
    tmp = df[sensor_cols].copy()
    tmp["_t"] = t
    for c in sensor_cols:
        tmp[f"_xt_{c}"] = tmp[c] * t
    tmp["_tt"] = t * t
    gm = tmp.groupby(df[ID_COL], sort=False).rolling(w, min_periods=2).mean().reset_index(level=0, drop=True)
    var_t = gm["_tt"] - gm["_t"] ** 2
    slopes = {
        f"{c}__slope{w}": ((gm[f"_xt_{c}"] - gm[c] * gm["_t"]) / var_t).replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        for c in sensor_cols
    }
    parts.append(pd.DataFrame(slopes))

    first = g.transform("first")
    for lag in lags:
        # Before enough history exists, the lag falls back to the earliest reading.
        parts.append(g.shift(lag).fillna(first).add_suffix(f"__lag{lag}"))
    feats = pd.concat(parts, axis=1).loc[df.index]
    out = pd.concat([df, feats], axis=1)
    names = [CYCLE_COL, *sensor_cols, *feats.columns]
    if include_settings:
        names = [*SETTING_COLS, *names]
    return out, names


def base_feature(name: str) -> str:
    """Map an engineered feature back to its source column (e.g. s_11__mean5 -> s_11)."""
    return name.split("__", 1)[0]
