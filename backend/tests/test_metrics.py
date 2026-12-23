import math

import numpy as np
import pytest

from pm_engine.models.metrics import nasa_score, nasa_score_terms, regression_metrics


def test_nasa_score_perfect_prediction_is_zero():
    assert nasa_score([10, 50, 100], [10, 50, 100]) == 0.0


def test_nasa_score_formula_matches_definition():
    # d = pred - true
    assert nasa_score_terms([20], [7])[0] == pytest.approx(math.exp(13 / 13) - 1)   # d=-13, early
    assert nasa_score_terms([20], [30])[0] == pytest.approx(math.exp(10 / 10) - 1)  # d=+10, late


def test_nasa_score_penalises_late_more_than_early():
    early = nasa_score([50], [30])  # d = -20
    late = nasa_score([50], [70])   # d = +20
    assert late > early
    assert late == pytest.approx(math.exp(2) - 1)
    assert early == pytest.approx(math.exp(20 / 13) - 1)


def test_nasa_score_is_a_sum():
    y, p = np.array([10, 20, 30]), np.array([12, 15, 30])
    assert nasa_score(y, p) == pytest.approx(nasa_score_terms(y, p).sum())


def test_regression_metrics_values():
    y = np.array([0.0, 10.0, 20.0, 30.0])
    p = np.array([2.0, 8.0, 22.0, 28.0])
    m = regression_metrics(y, p)
    assert m["mae"] == pytest.approx(2.0)
    assert m["rmse"] == pytest.approx(2.0)
    assert m["r2"] == pytest.approx(1 - 16 / 500)
    assert m["late_fraction"] == pytest.approx(0.5)


def test_regression_metrics_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        regression_metrics([1, 2], [1])
