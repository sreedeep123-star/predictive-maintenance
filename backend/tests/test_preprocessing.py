import numpy as np
import pandas as pd

from pm_engine.data.loader import add_train_rul
from pm_engine.data.preprocessing import CMAPSSPreprocessor, engine_level_split, make_windows
from pm_engine.data.schema import RUL_COL
from pm_engine.features.engineering import build_tabular_features


def test_rul_target_and_cap(small_frame):
    df = add_train_rul(small_frame)
    u1 = df[df.unit == 1]
    assert u1[RUL_COL].iloc[0] == 59 and u1[RUL_COL].iloc[-1] == 0
    capped = add_train_rul(small_frame, rul_cap=30)
    assert capped[RUL_COL].max() == 30
    assert (capped[RUL_COL] == np.minimum(df[RUL_COL], 30)).all()


def test_constant_sensors_dropped_and_scaling_uses_train_only(small_frame):
    pre = CMAPSSPreprocessor().fit(small_frame[small_frame.unit == 1])
    for s in ("s_1", "s_5", "s_16", "s_18", "s_19"):
        assert s in pre.dropped_cols
    out = pre.transform(small_frame)
    train_part = out[out.unit == 1][pre.feature_cols]
    assert np.allclose(train_part.mean(), 0, atol=1e-4)
    # Unit 2 was not seen during fit, so its statistics are not forced to N(0,1).
    assert not np.allclose(out[out.unit == 2][pre.feature_cols].mean(), 0, atol=1e-4)


def test_imputation_strategy(small_frame):
    df = small_frame.copy()
    df.loc[df.index[5], "s_2"] = np.nan          # mid-sequence -> forward fill
    df.loc[df.index[0], "s_3"] = np.nan          # first row -> train median
    pre = CMAPSSPreprocessor().fit(small_frame)
    pre.transform(df, record_imputation=True)
    assert pre.imputation_counts == {"forward_fill": 1, "median_fill": 1}


def test_preprocessor_persistence(tmp_path, small_frame):
    pre = CMAPSSPreprocessor().fit(small_frame)
    pre.save(tmp_path / "p.joblib")
    loaded = CMAPSSPreprocessor.load(tmp_path / "p.joblib")
    pd.testing.assert_frame_equal(pre.transform(small_frame), loaded.transform(small_frame))


def test_windows_never_cross_units(small_frame):
    df = add_train_rul(small_frame)
    df["marker"] = df["unit"].astype(float)
    X, y, units, cycles = make_windows(df, ["marker"], seq_len=10)
    assert all(np.all(X[i, :, 0] == units[i]) for i in range(len(X)))
    assert len(X) == (60 - 9) + (45 - 9)
    assert y[-1] == 0 and cycles[-1] == 45


def test_short_units_are_left_padded():
    df = pd.DataFrame({"unit": [1] * 4, "cycle": [1, 2, 3, 4], "f": [1.0, 2.0, 3.0, 4.0]})
    X, _, _, cyc = make_windows(df, ["f"], seq_len=6, target_col=None, last_only=True)
    assert X.shape == (1, 6, 1)
    assert X[0, :, 0].tolist() == [1, 1, 1, 2, 3, 4]
    assert cyc[0] == 4


def test_engine_level_split_is_disjoint_and_deterministic():
    units = np.arange(1, 101)
    tr, va = engine_level_split(units, 0.2, seed=7)
    assert len(va) == 20 and len(tr) == 80
    assert not set(tr) & set(va)
    tr2, va2 = engine_level_split(units, 0.2, seed=7)
    assert (va == va2).all()


def test_tabular_features_are_causal(small_frame):
    sensors = ["s_2", "s_3"]
    full, names = build_tabular_features(small_frame, sensors)
    truncated, _ = build_tabular_features(small_frame[small_frame.cycle <= 30], sensors)
    a = full[full.cycle <= 30].sort_values(["unit", "cycle"])[names].reset_index(drop=True)
    b = truncated.sort_values(["unit", "cycle"])[names].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-9)
