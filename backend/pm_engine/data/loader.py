"""Load and validate a C-MAPSS subset from disk."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from pm_engine.data.schema import CYCLE_COL, ID_COL, RUL_COL, file_names
from pm_engine.data.validation import (
    DataQualityReport,
    DataValidationError,
    read_raw_table,
    validate_rul_table,
    validate_sensor_table,
)


@dataclass
class CMAPSSSubset:
    name: str
    train: pd.DataFrame
    test: pd.DataFrame
    test_rul: pd.Series  # indexed by unit id
    reports: dict[str, DataQualityReport]


def add_train_rul(df: pd.DataFrame, rul_cap: int | None = None) -> pd.DataFrame:
    """RUL = max observed cycle for the unit - current cycle, optionally capped.

    Capping reflects that degradation is undetectable early in life: an engine
    at cycle 10 and cycle 50 may look identical, so forcing the model to
    distinguish RUL 300 from RUL 250 only adds label noise. The cost is that
    predictions saturate at the cap, so the model cannot report RUL above it.
    """
    out = df.copy()
    max_cycle = out.groupby(ID_COL)[CYCLE_COL].transform("max")
    out[RUL_COL] = (max_cycle - out[CYCLE_COL]).astype(float)
    if rul_cap is not None:
        out[RUL_COL] = out[RUL_COL].clip(upper=rul_cap)
    return out


def load_subset(raw_dir: Path, subset: str, strict: bool = True) -> CMAPSSSubset:
    names = file_names(subset)
    paths = {k: raw_dir / v for k, v in names.items()}
    missing = [str(p.name) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing files for {subset}: {missing}. Run the download step or upload them."
        )

    train, train_report = validate_sensor_table(read_raw_table(paths["train"]), "train", subset)
    test, test_report = validate_sensor_table(read_raw_table(paths["test"]), "test", subset)
    rul, rul_report = validate_rul_table(read_raw_table(paths["rul"]), test, subset)
    reports = {"train": train_report, "test": test_report, "rul": rul_report}

    if strict:
        for r in reports.values():
            if not r.is_valid:
                raise DataValidationError(r)
    return CMAPSSSubset(subset, train, test, rul, reports)
