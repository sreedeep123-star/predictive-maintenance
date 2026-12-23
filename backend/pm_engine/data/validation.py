"""Data-quality validation for C-MAPSS style files.

Every check produces a structured issue. Errors block the pipeline, warnings are
surfaced in the report and API but allow processing to continue. Nothing is
silently dropped: any row removed or value imputed later is counted here first.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from pm_engine.data.schema import ALL_COLS, CYCLE_COL, ID_COL, SENSOR_COLS, SETTING_COLS, SUBSET_FACTS

Severity = Literal["error", "warning", "info"]


class DataValidationError(ValueError):
    def __init__(self, report: "DataQualityReport"):
        self.report = report
        errors = [i.message for i in report.issues if i.severity == "error"]
        super().__init__(f"{report.file_kind} data failed validation: " + "; ".join(errors))


@dataclass
class Issue:
    severity: Severity
    check: str
    message: str
    details: dict = field(default_factory=dict)


@dataclass
class DataQualityReport:
    file_kind: str
    subset: str | None
    n_rows: int = 0
    n_columns: int = 0
    n_units: int = 0
    issues: list[Issue] = field(default_factory=list)
    missing_by_column: dict[str, int] = field(default_factory=dict)
    column_stats: dict[str, dict[str, float]] = field(default_factory=dict)
    cycles_per_unit: dict[str, float] = field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    def add(self, severity: Severity, check: str, message: str, **details) -> None:
        self.issues.append(Issue(severity, check, message, details))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["is_valid"] = self.is_valid
        d["n_errors"] = sum(i.severity == "error" for i in self.issues)
        d["n_warnings"] = sum(i.severity == "warning" for i in self.issues)
        return d


def read_raw_table(path_or_buffer) -> pd.DataFrame:
    """Read a whitespace-delimited file without assuming it is well formed."""
    df = pd.read_csv(path_or_buffer, sep=r"\s+", header=None, dtype=str, engine="python")
    # The official files have trailing whitespace which can create empty columns.
    df = df.dropna(axis=1, how="all")
    return df


def validate_sensor_table(
    raw: pd.DataFrame, file_kind: Literal["train", "test"], subset: str | None = None
) -> tuple[pd.DataFrame, DataQualityReport]:
    """Validate a raw train/test table and return a typed frame plus its report.

    The returned frame has exact-duplicate rows removed (reported), but is
    otherwise unmodified: missing values are left for the preprocessor's
    documented imputation strategy.
    """
    report = DataQualityReport(file_kind=file_kind, subset=subset)
    report.n_rows, report.n_columns = raw.shape

    if raw.empty:
        report.add("error", "non_empty", "File contains no rows.")
        return pd.DataFrame(columns=ALL_COLS), report

    if raw.shape[1] != len(ALL_COLS):
        missing = ALL_COLS[raw.shape[1]:] if raw.shape[1] < len(ALL_COLS) else []
        report.add(
            "error",
            "column_count",
            f"Expected {len(ALL_COLS)} columns (unit, cycle, 3 settings, 21 sensors) "
            f"but found {raw.shape[1]}.",
            expected=len(ALL_COLS),
            found=int(raw.shape[1]),
            missing_columns=missing,
        )
        return pd.DataFrame(columns=ALL_COLS), report

    df = raw.copy()
    df.columns = ALL_COLS

    # Type coercion: anything non-numeric is invalid, never silently zeroed.
    numeric = df.apply(pd.to_numeric, errors="coerce")
    originally_blank = df.isna()
    invalid_mask = numeric.isna() & ~originally_blank
    n_invalid = int(invalid_mask.values.sum())
    if n_invalid:
        examples = {
            c: df.loc[invalid_mask[c], c].head(3).tolist()
            for c in ALL_COLS
            if invalid_mask[c].any()
        }
        report.add(
            "warning",
            "non_numeric_values",
            f"{n_invalid} non-numeric values were converted to missing.",
            count=n_invalid,
            examples=examples,
        )
    df = numeric

    inf_mask = np.isinf(df.to_numpy(dtype=float))
    if inf_mask.any():
        report.add("warning", "infinite_values", f"{int(inf_mask.sum())} infinite values set to missing.")
        df = df.mask(np.isinf(df))

    missing = df.isna().sum()
    report.missing_by_column = {c: int(v) for c, v in missing.items() if v}
    id_missing = int(df[[ID_COL, CYCLE_COL]].isna().any(axis=1).sum())
    if id_missing:
        report.add(
            "error",
            "identifier_missing",
            f"{id_missing} rows have a missing/invalid unit id or cycle; they cannot be placed in time.",
            rows=id_missing,
        )
    feature_missing = int(df[SETTING_COLS + SENSOR_COLS].isna().values.sum())
    if feature_missing:
        report.add(
            "warning",
            "missing_values",
            f"{feature_missing} missing sensor/setting values; they will be imputed by "
            "per-unit forward fill, then training-set medians.",
            count=feature_missing,
        )

    if id_missing:
        return df, report

    non_int = ~np.isclose(df[[ID_COL, CYCLE_COL]].to_numpy(dtype=float) % 1, 0)
    if non_int.any():
        report.add("error", "identifier_type", "Unit ids and cycles must be integers.")
        return df, report
    df[ID_COL] = df[ID_COL].astype(int)
    df[CYCLE_COL] = df[CYCLE_COL].astype(int)

    if (df[ID_COL] <= 0).any() or (df[CYCLE_COL] <= 0).any():
        report.add("error", "identifier_range", "Unit ids and cycles must be positive.")

    exact_dupes = int(df.duplicated().sum())
    if exact_dupes:
        report.add(
            "warning",
            "duplicate_rows",
            f"{exact_dupes} exact duplicate rows removed.",
            count=exact_dupes,
        )
        df = df.drop_duplicates().reset_index(drop=True)

    key_dupes = df.duplicated([ID_COL, CYCLE_COL], keep=False)
    if key_dupes.any():
        report.add(
            "error",
            "conflicting_duplicates",
            f"{int(key_dupes.sum())} rows share a (unit, cycle) key with different readings.",
            examples=df.loc[key_dupes, [ID_COL, CYCLE_COL]].head(5).to_dict("records"),
        )

    # Cycle sequence integrity per unit.
    df = df.sort_values([ID_COL, CYCLE_COL], kind="mergesort").reset_index(drop=True)
    g = df.groupby(ID_COL)[CYCLE_COL]
    starts = g.min()
    bad_start = starts[starts != 1]
    if len(bad_start):
        report.add(
            "warning",
            "cycle_start",
            f"{len(bad_start)} units do not start at cycle 1.",
            units=bad_start.index[:10].tolist(),
        )
    gaps = g.apply(lambda s: int((s.diff().dropna() != 1).sum()))
    gap_units = gaps[gaps > 0]
    if len(gap_units):
        report.add(
            "warning",
            "cycle_gaps",
            f"{len(gap_units)} units have non-consecutive cycles.",
            units=gap_units.index[:10].tolist(),
        )

    report.n_units = int(df[ID_COL].nunique())
    lengths = g.max()
    report.cycles_per_unit = {
        "min": float(lengths.min()),
        "median": float(lengths.median()),
        "max": float(lengths.max()),
        "mean": float(lengths.mean()),
    }
    report.column_stats = {
        c: {
            "mean": float(df[c].mean()),
            "std": float(df[c].std()),
            "min": float(df[c].min()),
            "max": float(df[c].max()),
        }
        for c in SETTING_COLS + SENSOR_COLS
    }

    constant = [c for c in SENSOR_COLS if df[c].std() < 1e-4]
    if constant:
        report.add(
            "info",
            "constant_sensors",
            f"{len(constant)} sensors are (near-)constant and carry no degradation signal.",
            sensors=constant,
        )

    if subset in SUBSET_FACTS:
        facts = SUBSET_FACTS[subset]
        exp_rows, exp_units = facts[f"{file_kind}_rows"], facts[f"{file_kind}_units"]
        if report.n_rows != exp_rows or report.n_units != exp_units:
            report.add(
                "warning",
                "reference_counts",
                f"Expected {exp_rows} rows / {exp_units} units for official {subset} {file_kind} "
                f"data, found {report.n_rows} / {report.n_units}.",
            )
    return df, report


def validate_rul_table(
    raw: pd.DataFrame, test_df: pd.DataFrame | None, subset: str | None = None
) -> tuple[pd.Series, DataQualityReport]:
    """Validate ground-truth RUL labels (one row per test unit, in unit order)."""
    report = DataQualityReport(file_kind="rul", subset=subset)
    report.n_rows, report.n_columns = raw.shape
    if raw.shape[1] != 1:
        report.add("error", "column_count", f"RUL file must have 1 column, found {raw.shape[1]}.")
        return pd.Series(dtype=float), report
    values = pd.to_numeric(raw.iloc[:, 0], errors="coerce")
    if values.isna().any():
        report.add("error", "invalid_values", f"{int(values.isna().sum())} RUL labels are not numeric.")
    if (values < 0).any():
        report.add("error", "negative_rul", "RUL labels must be non-negative.")
    if test_df is not None and len(test_df):
        units = np.sort(test_df[ID_COL].unique())
        if len(units) != len(values):
            report.add(
                "error",
                "length_mismatch",
                f"{len(values)} RUL labels for {len(units)} test units.",
            )
        else:
            values.index = units
    report.n_units = len(values)
    return values.rename("RUL"), report
