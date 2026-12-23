"""Shared fixtures.

Environment is configured before any project import so module-level settings
(database URL, artifact paths, small training budgets) point at a temp dir.
The synthetic dataset below exists only to exercise code paths in CI; it is
never used for reported results.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_TMP = Path(tempfile.mkdtemp(prefix="pm_engine_tests_"))
os.environ.update({
    "PM_DATA_DIR": str(_TMP / "data"),
    "PM_ARTIFACTS_DIR": str(_TMP / "artifacts"),
    "DATABASE_URL": f"sqlite:///{(_TMP / 'test.db').as_posix()}",
    "PM_LSTM_EPOCHS": "3",
    "PM_LSTM_HIDDEN": "16",
    "PM_LSTM_LAYERS": "1",
    "PM_LGBM_ESTIMATORS": "60",
    "PM_SEQUENCE_LENGTH": "15",
    "PM_LOG_LEVEL": "WARNING",
})

from pm_engine.data.schema import ALL_COLS, SENSOR_COLS  # noqa: E402

DEGRADING = {"s_2": 0.6, "s_3": 9.0, "s_4": 12.0, "s_7": -1.0, "s_11": 0.5, "s_12": -0.8,
             "s_15": 0.05, "s_17": 3.0, "s_20": -0.4, "s_21": -0.25}


def synthetic_unit(unit: int, life: int, rng: np.random.Generator, observed: int | None = None) -> pd.DataFrame:
    n = observed or life
    cycles = np.arange(1, n + 1)
    health = np.exp((cycles - life) / 40.0)  # ~0 early, 1 at failure
    data = {
        "unit": unit, "cycle": cycles,
        "setting_1": rng.normal(0, 0.002, n), "setting_2": rng.normal(0, 0.0003, n),
        "setting_3": np.full(n, 100.0),
    }
    for i, s in enumerate(SENSOR_COLS):
        base = 100.0 + 10 * i
        if s in DEGRADING:
            data[s] = base + DEGRADING[s] * health * 5 + rng.normal(0, abs(DEGRADING[s]) * 0.3, n)
        elif s in ("s_1", "s_5", "s_16", "s_18", "s_19"):
            data[s] = np.full(n, base)
        else:
            data[s] = base + rng.normal(0, 0.5, n)
    return pd.DataFrame(data)[ALL_COLS]


def write_synthetic_subset(raw_dir: Path, subset: str = "FD001", n_train: int = 40,
                           n_test: int = 25, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    raw_dir.mkdir(parents=True, exist_ok=True)
    train = pd.concat([synthetic_unit(u, int(rng.integers(130, 220)), rng) for u in range(1, n_train + 1)])
    tests, ruls = [], []
    for u in range(1, n_test + 1):
        life = int(rng.integers(130, 220))
        obs = int(rng.integers(20, life - 5))
        tests.append(synthetic_unit(u, life, rng, observed=obs))
        ruls.append(life - obs)
    fmt = lambda df: "\n".join(" ".join(f"{v:.4f}" if isinstance(v, float) else str(v)  # noqa: E731
                                        for v in row) for row in df.itertuples(index=False))
    (raw_dir / f"train_{subset}.txt").write_text(fmt(train) + "\n")
    (raw_dir / f"test_{subset}.txt").write_text(fmt(pd.concat(tests)) + "\n")
    (raw_dir / f"RUL_{subset}.txt").write_text("\n".join(map(str, ruls)) + "\n")


@pytest.fixture(scope="session")
def tmp_root() -> Path:
    return _TMP


@pytest.fixture(scope="session")
def synthetic_raw(tmp_root) -> Path:
    raw = tmp_root / "data" / "raw"
    write_synthetic_subset(raw)
    return raw


@pytest.fixture
def small_frame() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return pd.concat([synthetic_unit(1, 60, rng), synthetic_unit(2, 45, rng)], ignore_index=True)
