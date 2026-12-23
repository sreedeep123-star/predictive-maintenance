import numpy as np
import pytest
from scipy.optimize import Bounds, LinearConstraint, milp

from pm_engine.scheduling.cost_model import (
    CostParams,
    age_replacement_policy,
    excess_cost,
    expected_cost_curves,
)
from pm_engine.scheduling.optimizer import EngineInput, ScheduleConstraints, optimize_schedule
from pm_engine.scheduling.reliability import ResidualModel, risk_level, risk_summary
from pm_engine.scheduling.savings import backtest

P = CostParams(preventive_cost=10_000, failure_cost=50_000, downtime_cost_per_cycle=1_000,
               planned_downtime_cycles=1, unplanned_downtime_cycles=5, inspection_cost=0,
               inspection_interval_cycles=10)


def test_expected_cost_deterministic_life():
    curves = expected_cost_curves(np.array([20.0]), np.array([10, 20, 30]), P)
    assert curves["p_fail"].tolist() == [0, 0, 1]
    assert curves["expected_cycles"].tolist() == [10, 20, 20]
    assert curves["expected_cost"].tolist() == [P.preventive_total, P.preventive_total, P.failure_total]


def test_age_replacement_matches_brute_force():
    life = np.array([100, 120, 140, 160, 180, 200], dtype=float)
    res = age_replacement_policy(life, P)
    best = min(
        ((P.preventive_total * (life >= a).mean() + P.failure_total * (life < a).mean())
         / np.minimum(life, a).mean(), a) for a in range(1, 202)
    )
    assert res["optimal_cost_rate"] == pytest.approx(best[0])
    assert res["optimal_age"] == best[1]
    assert res["run_to_failure_cost_rate"] == pytest.approx(P.failure_total / life.mean())


def test_cost_params_validation():
    with pytest.raises(ValueError):
        CostParams(preventive_cost=100, failure_cost=50, downtime_cost_per_cycle=0).validate()


def test_residual_model_bins_and_risk():
    rng = np.random.default_rng(0)
    pred = rng.uniform(0, 125, 4000)
    true = pred + rng.normal(0, 5 + pred / 10, 4000)
    rm = ResidualModel.fit(pred, true, n_bins=5)
    low, high = rm.residuals_for(5).std(), rm.residuals_for(120).std()
    assert high > low  # heteroscedastic errors captured
    s = rm.life_samples(10)
    assert (s >= 0).all()
    r = risk_summary(s)
    assert 0 <= r["failure_prob"]["10"] <= r["failure_prob"]["30"] <= 1
    assert r["safe_operating_cycles"] <= r["rul_p50"]
    assert ResidualModel.from_dict(rm.to_dict()).residuals_for(50).tolist() == rm.residuals_for(50).tolist()
    assert risk_level(0.6) == "critical" and risk_level(0.01) == "low"


def _residuals():
    rng = np.random.default_rng(1)
    pred = rng.uniform(0, 125, 3000)
    return ResidualModel.fit(pred, pred + rng.normal(0, 8, 3000), n_bins=4)


def test_optimizer_respects_capacity_and_blocked_periods():
    engines = [EngineInput(unit=i, predicted_rul=8 + i, current_cycle=100) for i in range(12)]
    cons = ScheduleConstraints(max_maintenance_per_period=2, period_length_cycles=5,
                               planning_horizon_cycles=60, blocked_periods=(1,))
    res = optimize_schedule(engines, _residuals(), P, cons, g_star=300.0)
    assert res["solver"]["status"] == "optimal"
    loads = {p["period"]: p["count"] for p in res["period_load"]}
    assert max(loads.values()) <= 2
    assert loads[1] == 0
    assert sum(loads.values()) + res["n_deferred"] == len(engines)


def test_assignment_solution_matches_milp_objective():
    rng = np.random.default_rng(3)
    engines = [EngineInput(unit=i, predicted_rul=float(rng.uniform(5, 120)), current_cycle=50)
               for i in range(25)]
    cons = ScheduleConstraints(max_maintenance_per_period=2, period_length_cycles=5, planning_horizon_cycles=50)
    rm = _residuals()
    res = optimize_schedule(engines, rm, P, cons, g_star=250.0)

    # Rebuild the cost matrix independently and solve as a true MILP.
    Pn, n = cons.n_periods, len(engines)
    taus = np.array([*(np.arange(Pn) * 5), 50])
    cost = np.array([excess_cost(expected_cost_curves(rm.life_samples(e.predicted_rul), taus, P), 250.0)
                     for e in engines])
    A_eq = np.kron(np.eye(n), np.ones(Pn + 1))
    A_cap = np.hstack([np.eye(Pn + 1)[:Pn]] * n)
    m = milp(cost.ravel(), constraints=[LinearConstraint(A_eq, 1, 1), LinearConstraint(A_cap, 0, 2)],
             integrality=np.ones(n * (Pn + 1)), bounds=Bounds(0, 1))
    assert res["solver"]["objective"] == pytest.approx(m.fun, rel=1e-6)


def test_backtest_outcomes():
    plans = [
        {"unit": 1, "true_rul": 50, "current_cycle": 100, "scheduled_tau": 30, "optimal_tau": 30},
        {"unit": 2, "true_rul": 10, "current_cycle": 100, "scheduled_tau": 20, "optimal_tau": 20},
        {"unit": 3, "true_rul": 200, "current_cycle": 10, "scheduled_tau": None, "optimal_tau": 40},
    ]
    bt = backtest(plans, fixed_age=150, params=P, horizon=60)
    pred = bt["policies"]["predictive"]
    assert pred["failures"] == 1 and pred["preventive_actions"] == 2
    assert pred["operating_cycles"] == 30 + 10 + 60  # deferred engine held until horizon
    rtf = bt["policies"]["run_to_failure"]
    assert rtf["failures"] == 3 and rtf["operating_cycles"] == 260
