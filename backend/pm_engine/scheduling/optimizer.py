"""Fleet-level cost-aware maintenance scheduling.

Decision: assign each engine i to one maintenance period p (or defer it past
the planning horizon). Period p starts at tau_p = p * period_length cycles.

    minimise   sum_{i,p} J_i(tau_p) x_{i,p}
    subject to sum_p x_{i,p} = 1                     for every engine i
               sum_i x_{i,p} <= capacity              for every period p
               x_{i,p} = 0     if p is blocked or tau_p < min_lead_cycles
               x_{i,p} in {0, 1}

J_i is the renewal-reward excess cost from ``cost_model``. This integer
program is a transportation problem; replicating each period into
``capacity`` identical slots (plus one private "defer" slot per engine) turns
it into a rectangular linear assignment problem with the same optimum, solved
exactly in polynomial time by the Hungarian algorithm. The test suite checks
the objective against HiGHS branch-and-bound on the original formulation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from pm_engine.logging_config import get_logger
from pm_engine.scheduling.cost_model import CostParams, excess_cost, expected_cost_curves
from pm_engine.scheduling.reliability import ResidualModel, risk_level, risk_summary

log = get_logger(__name__)


@dataclass(frozen=True)
class ScheduleConstraints:
    max_maintenance_per_period: int = 3
    period_length_cycles: int = 5
    planning_horizon_cycles: int = 150
    blocked_periods: tuple[int, ...] = ()
    min_lead_cycles: int = 0

    def validate(self) -> None:
        if self.max_maintenance_per_period < 1:
            raise ValueError("Capacity must be at least 1 per period.")
        if self.period_length_cycles < 1 or self.planning_horizon_cycles < self.period_length_cycles:
            raise ValueError("Horizon must cover at least one period.")

    @property
    def n_periods(self) -> int:
        return self.planning_horizon_cycles // self.period_length_cycles


def auto_capacity(n_engines: int) -> int:
    return max(1, int(np.ceil(0.05 * n_engines)))


@dataclass
class EngineInput:
    unit: int
    predicted_rul: float
    current_cycle: int
    true_rul: float | None = None


@dataclass
class EnginePlan:
    unit: int
    current_cycle: int
    predicted_rul: float
    true_rul: float | None
    risk: dict
    risk_level: str
    optimal_tau: int
    scheduled_tau: int | None
    scheduled_period: int | None
    deferred: bool
    capacity_delay: int
    p_fail_before_maintenance: float
    expected_cost: float
    expected_cycles: float
    excess_cost: float
    curve: dict = field(default_factory=dict)


def _engine_curves(engine: EngineInput, residuals: ResidualModel, params: CostParams,
                   taus: np.ndarray, g_star: float):
    samples = residuals.life_samples(engine.predicted_rul)
    curves = expected_cost_curves(samples, taus, params, include_inspection=True)
    return samples, curves, excess_cost(curves, g_star)


def optimize_schedule(
    engines: list[EngineInput],
    residuals: ResidualModel,
    params: CostParams,
    constraints: ScheduleConstraints,
    g_star: float,
) -> dict:
    params.validate()
    constraints.validate()
    P = constraints.n_periods
    Lp = constraints.period_length_cycles
    H = constraints.planning_horizon_cycles
    taus_fine = np.arange(0, H + 1)
    period_taus = np.arange(P) * Lp
    n = len(engines)
    if n == 0:
        raise ValueError("No engines to schedule.")

    # Columns: P periods + 1 "defer beyond horizon" option.
    cost = np.zeros((n, P + 1))
    per_engine = []
    for i, e in enumerate(engines):
        samples, curves, J = _engine_curves(e, residuals, params, taus_fine, g_star)
        cost[i, :P] = J[period_taus]
        cost[i, P] = J[H]
        per_engine.append((samples, curves, J))

    allowed = np.ones(P + 1, dtype=bool)
    for p in constraints.blocked_periods:
        if 0 <= p < P:
            allowed[p] = False
    allowed[:P] &= period_taus >= constraints.min_lead_cycles

    K = constraints.max_maintenance_per_period
    x, solver = _solve_assignment(cost, allowed, K)

    plans: list[EnginePlan] = []
    for i, e in enumerate(engines):
        samples, curves, J = per_engine[i]
        choice = int(np.argmax(x[i]))
        deferred = choice == P
        tau = H if deferred else int(period_taus[choice])
        opt_tau = int(taus_fine[np.argmin(J)])
        risk = risk_summary(samples)
        plans.append(EnginePlan(
            unit=e.unit,
            current_cycle=e.current_cycle,
            predicted_rul=float(e.predicted_rul),
            true_rul=None if e.true_rul is None else float(e.true_rul),
            risk=risk,
            risk_level=risk_level(risk["failure_prob"]["30"]),
            optimal_tau=opt_tau,
            scheduled_tau=None if deferred else tau,
            scheduled_period=None if deferred else choice,
            deferred=deferred,
            capacity_delay=max(0, tau - opt_tau) if not deferred else max(0, H - opt_tau),
            p_fail_before_maintenance=float(curves["p_fail"][tau]),
            expected_cost=float(curves["expected_cost"][tau]),
            expected_cycles=float(curves["expected_cycles"][tau]),
            excess_cost=float(J[tau]),
            curve={
                "tau": taus_fine[::2].tolist(),
                "excess_cost": J[::2].round(2).tolist(),
                "p_fail": curves["p_fail"][::2].round(4).tolist(),
            },
        ))

    load = x[:, :P].sum(axis=0).astype(int).tolist()
    return {
        "solver": solver,
        "plans": [asdict(p) for p in plans],
        "period_load": [{"period": p, "start_cycle": int(period_taus[p]), "count": load[p],
                         "blocked": not bool(allowed[p])} for p in range(P)],
        "n_deferred": int(x[:, P].sum()),
    }


def _solve_assignment(cost: np.ndarray, allowed: np.ndarray, capacity: int) -> tuple[np.ndarray, dict]:
    """Exact solution via slot expansion: each allowed period becomes ``capacity``
    identical columns and every engine gets a private "defer" column."""
    n, cols = cost.shape
    P = cols - 1
    periods = [p for p in range(P) if allowed[p]]
    col_period = np.repeat(periods, min(capacity, n)) if periods else np.empty(0, dtype=int)
    expanded = np.hstack([cost[:, col_period], np.full((n, n), np.inf)])
    expanded[np.arange(n), len(col_period) + np.arange(n)] = cost[:, P]
    big = 2.0 * (n + 1) * (np.abs(cost).max() + 1.0)
    rows, picked = linear_sum_assignment(np.where(np.isfinite(expanded), expanded, big))
    x = np.zeros_like(cost)
    for i, c in zip(rows, picked):
        x[i, col_period[c] if c < len(col_period) else P] = 1
    return x, {"method": "exact assignment (Hungarian algorithm on capacity-expanded slots)",
               "status": "optimal", "objective": float((cost * x).sum())}
