"""Reusable, persistable preprocessing for C-MAPSS.

Missing-value strategy (documented, applied identically to train and test):
  1. Forward-fill within each unit. Sensor values drift slowly, so carrying the
     last observation forward is a causal estimate that never uses the future.
  2. Any value still missing (a unit's leading rows) is filled with the
     training-set median of that column.
The number of values imputed at each step is recorded on the instance.

Normalisation: FD002/FD004 run under six operating conditions, which shift
sensor levels far more than degradation does. Regimes are detected by
clustering the operating settings, and sensors are z-scored per regime so the
remaining variation reflects health rather than flight condition. For
single-condition subsets this reduces to ordinary global z-scoring.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from pm_engine.data.schema import CYCLE_COL, ID_COL, RUL_COL, SENSOR_COLS, SETTING_COLS
from pm_engine.logging_config import get_logger

log = get_logger(__name__)

REGIME_COL = "regime"


@dataclass
class CMAPSSPreprocessor:
    constant_std_threshold: float = 1e-4
    max_operating_regimes: int = 6
    seed: int = 42

    feature_cols: list[str] = field(default_factory=list)
    dropped_cols: dict[str, str] = field(default_factory=dict)
    medians: dict[str, float] = field(default_factory=dict)
    n_regimes: int = 1
    regime_model: KMeans | None = None
    setting_mean: np.ndarray | None = None
    setting_std: np.ndarray | None = None
    regime_stats: dict[int, dict[str, tuple[float, float]]] = field(default_factory=dict)
    imputation_counts: dict[str, int] = field(default_factory=dict)
    fitted: bool = False

    # ---------------------------------------------------------------- regimes
    def _fit_regimes(self, settings: np.ndarray) -> None:
        self.setting_mean = settings.mean(axis=0)
        self.setting_std = settings.std(axis=0) + 1e-12
        z = (settings - self.setting_mean) / self.setting_std
        total_ss = float((z**2).sum())
        km = KMeans(n_clusters=self.max_operating_regimes, n_init=10, random_state=self.seed)
        km.fit(z)
        # Discrete operating conditions collapse almost all setting variance
        # into the cluster centres; continuous noise (FD001/FD003) does not.
        explained = 1.0 - km.inertia_ / max(total_ss, 1e-12)
        if explained > 0.99:
            self.n_regimes = self.max_operating_regimes
            self.regime_model = km
        else:
            self.n_regimes = 1
            self.regime_model = None
        log.info("operating regimes detected", extra={"n_regimes": self.n_regimes,
                                                      "variance_explained": round(explained, 5)})

    def assign_regimes(self, df: pd.DataFrame) -> np.ndarray:
        if self.regime_model is None:
            return np.zeros(len(df), dtype=int)
        z = (df[SETTING_COLS].to_numpy(dtype=float) - self.setting_mean) / self.setting_std
        return self.regime_model.predict(z)

    # ------------------------------------------------------------- imputation
    def _impute(self, df: pd.DataFrame, record: bool) -> pd.DataFrame:
        cols = SETTING_COLS + SENSOR_COLS
        before = int(df[cols].isna().values.sum())
        df[cols] = df.groupby(ID_COL, sort=False)[cols].ffill()
        after_ffill = int(df[cols].isna().values.sum())
        df[cols] = df[cols].fillna(self.medians)
        if record:
            self.imputation_counts = {
                "forward_fill": before - after_ffill,
                "median_fill": after_ffill,
            }
        return df

    # -------------------------------------------------------------------- fit
    def fit(self, train: pd.DataFrame) -> "CMAPSSPreprocessor":
        df = train.sort_values([ID_COL, CYCLE_COL]).copy()
        self.medians = {c: float(df[c].median()) for c in SETTING_COLS + SENSOR_COLS}
        df = self._impute(df, record=True)
        self._fit_regimes(df[SETTING_COLS].to_numpy(dtype=float))
        df[REGIME_COL] = self.assign_regimes(df)

        self.dropped_cols = {}
        keep: list[str] = []
        for c in SENSOR_COLS:
            within_std = df.groupby(REGIME_COL)[c].std().fillna(0).max()
            n_unique = df.groupby(REGIME_COL)[c].nunique().max()
            if within_std < self.constant_std_threshold:
                self.dropped_cols[c] = f"constant within operating regime (std={within_std:.2e})"
            elif n_unique <= 2:
                self.dropped_cols[c] = f"only {n_unique} distinct values per regime (quantisation, no trend)"
            else:
                keep.append(c)
        self.feature_cols = keep

        self.regime_stats = {}
        for r, grp in df.groupby(REGIME_COL):
            self.regime_stats[int(r)] = {
                c: (float(grp[c].mean()), float(grp[c].std() or 1.0)) for c in keep
            }
        self.fitted = True
        log.info("preprocessor fitted", extra={"features": keep, "dropped": list(self.dropped_cols)})
        return self

    # -------------------------------------------------------------- transform
    def transform(self, df: pd.DataFrame, record_imputation: bool = False) -> pd.DataFrame:
        """Return a frame with id/cycle/settings/regime plus normalised features."""
        if not self.fitted:
            raise RuntimeError("Preprocessor must be fitted before transform.")
        out = df.sort_values([ID_COL, CYCLE_COL]).reset_index(drop=True).copy()
        out = self._impute(out, record=record_imputation)
        out[REGIME_COL] = self.assign_regimes(out)
        normed = np.empty((len(out), len(self.feature_cols)), dtype=np.float32)
        regimes = out[REGIME_COL].to_numpy()
        for r, stats in self.regime_stats.items():
            mask = regimes == r
            if not mask.any():
                continue
            for j, c in enumerate(self.feature_cols):
                mu, sd = stats[c]
                normed[mask, j] = (out.loc[mask, c].to_numpy(dtype=float) - mu) / sd
        keep = [ID_COL, CYCLE_COL, *SETTING_COLS, REGIME_COL]
        if RUL_COL in out.columns:
            keep.append(RUL_COL)
        result = out[keep].copy()
        result[self.feature_cols] = normed
        return result

    def fit_transform(self, train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train).transform(train)

    # ------------------------------------------------------------ persistence
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "CMAPSSPreprocessor":
        obj = joblib.load(path)
        if not isinstance(obj, CMAPSSPreprocessor):
            raise TypeError(f"{path} does not contain a CMAPSSPreprocessor")
        return obj

    def describe(self) -> dict:
        return {
            "feature_cols": self.feature_cols,
            "dropped_cols": self.dropped_cols,
            "n_regimes": self.n_regimes,
            "imputation_counts": self.imputation_counts,
            "missing_value_strategy": "per-unit forward fill, then training-set median",
            "normalisation": "z-score per operating regime" if self.n_regimes > 1 else "global z-score",
        }


# ------------------------------------------------------------------ windows
def make_windows(
    df: pd.DataFrame,
    feature_cols: list[str],
    seq_len: int,
    target_col: str | None = RUL_COL,
    last_only: bool = False,
    min_end_cycle: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    """Build sliding windows per unit; windows never span two units.

    Units with fewer than ``seq_len`` cycles are left-padded by repeating their
    first observation (an engine's state before it was observed is best
    approximated by its earliest reading). Training windows start at
    ``min_end_cycle`` (default ``seq_len``) so padding stays rare.

    Returns (X[n, seq_len, f], y[n] or None, unit_ids[n], end_cycles[n]).
    """
    xs, ys, units, cycles = [], [], [], []
    min_end = seq_len if min_end_cycle is None else min_end_cycle
    for unit, grp in df.groupby(ID_COL, sort=True):
        feats = grp[feature_cols].to_numpy(dtype=np.float32)
        cyc = grp[CYCLE_COL].to_numpy()
        tgt = grp[target_col].to_numpy(dtype=np.float32) if target_col else None
        n = len(grp)
        if n < seq_len:
            feats = np.vstack([np.repeat(feats[:1], seq_len - n, axis=0), feats])
            pad = seq_len - n
        else:
            pad = 0
        if last_only:
            ends = [n - 1]
        else:
            first = min(max(min_end - 1, 0), n - 1)
            ends = range(first, n)
        for e in ends:
            pe = e + pad
            xs.append(feats[pe - seq_len + 1: pe + 1])
            units.append(unit)
            cycles.append(cyc[e])
            if tgt is not None:
                ys.append(tgt[e])
    X = np.stack(xs) if xs else np.empty((0, seq_len, len(feature_cols)), dtype=np.float32)
    y = np.asarray(ys, dtype=np.float32) if target_col else None
    return X, y, np.asarray(units), np.asarray(cycles)


def engine_level_split(
    units: np.ndarray | list, val_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split engine ids (not rows) so no engine appears in both sets."""
    u = np.unique(np.asarray(units))
    rng = np.random.default_rng(seed)
    rng.shuffle(u)
    n_val = max(1, int(round(len(u) * val_fraction)))
    return np.sort(u[n_val:]), np.sort(u[:n_val])
