import pandas as pd
import pytest

from pm_engine.data.loader import load_subset
from pm_engine.data.validation import DataValidationError, validate_rul_table, validate_sensor_table


def _checks(report, severity=None):
    return {i.check for i in report.issues if severity is None or i.severity == severity}


def test_valid_frame_passes(small_frame):
    df, rep = validate_sensor_table(small_frame.astype(str), "train")
    assert rep.is_valid
    assert rep.n_units == 2
    assert "constant_sensors" in _checks(rep, "info")


def test_wrong_column_count_is_error(small_frame):
    _, rep = validate_sensor_table(small_frame.iloc[:, :20].astype(str), "train")
    assert not rep.is_valid
    assert "column_count" in _checks(rep, "error")


def test_non_numeric_values_reported_not_dropped(small_frame):
    raw = small_frame.astype(str)
    raw.iloc[3, 7] = "abc"
    df, rep = validate_sensor_table(raw, "train")
    assert "non_numeric_values" in _checks(rep, "warning")
    assert "missing_values" in _checks(rep, "warning")
    assert df.iloc[3, 7] != df.iloc[3, 7]  # NaN, left for documented imputation
    assert len(df) == len(small_frame)


def test_exact_duplicates_removed_and_reported(small_frame):
    raw = pd.concat([small_frame, small_frame.iloc[[5]]]).astype(str)
    df, rep = validate_sensor_table(raw, "train")
    assert "duplicate_rows" in _checks(rep, "warning")
    assert len(df) == len(small_frame)


def test_conflicting_duplicates_are_error(small_frame):
    dup = small_frame.iloc[[5]].copy()
    dup["s_2"] += 1.0
    _, rep = validate_sensor_table(pd.concat([small_frame, dup]).astype(str), "train")
    assert "conflicting_duplicates" in _checks(rep, "error")


def test_cycle_gaps_and_missing_ids(small_frame):
    gapped = small_frame.drop(index=[10, 11])
    _, rep = validate_sensor_table(gapped.astype(str), "train")
    assert "cycle_gaps" in _checks(rep, "warning")

    bad = small_frame.astype(str)
    bad.iloc[0, 0] = "x"
    _, rep = validate_sensor_table(bad, "train")
    assert "identifier_missing" in _checks(rep, "error")


def test_rul_length_mismatch(small_frame):
    df, _ = validate_sensor_table(small_frame.astype(str), "test")
    _, rep = validate_rul_table(pd.DataFrame(["10", "20", "30"]), df)
    assert "length_mismatch" in _checks(rep, "error")
    series, rep = validate_rul_table(pd.DataFrame(["10", "20"]), df)
    assert rep.is_valid and list(series.index) == [1, 2]


def test_load_subset_strict_raises_on_invalid(tmp_path, small_frame):
    for kind in ("train", "test"):
        (tmp_path / f"{kind}_FD001.txt").write_text(
            small_frame.to_string(index=False, header=False))
    (tmp_path / "RUL_FD001.txt").write_text("10\n")  # 1 label for 2 units
    with pytest.raises(DataValidationError):
        load_subset(tmp_path, "FD001", strict=True)
