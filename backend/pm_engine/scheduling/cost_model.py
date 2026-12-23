"""Expected-cost model for maintenance timing.

Notation (all times in operating cycles from "now"):
  T          random remaining life of the engine (from ResidualModel samples)
  tau        planned maintenance time
  C_p' = C_p + d_p * c_d      preventive cost incl. planned downtime
  C_f' = C_f + d_u * c_d      failure cost incl. unplanned downtime
  C_i, I     inspection cost and interval (condition monitoring)

If T < tau the engine fails first (corrective action), otherwise it is
maintained at tau:
  E[C(tau)] = P(T >= tau) C_p' + P(T < tau) C_f' + C_i E[floor(min(T,tau)/I)]
  L(tau)    = E[min(T, tau)]           expected cycles of useful operation

Minimising E[C(tau)] alone is degenerate (always maintain immediately), because
it ignores the value of remaining life. Renewal-reward theory gives the
correct trade-off: with g* the optimal long-run cost per cycle of a fleet
engine, the excess cost of a decision is
  J(tau) = E[C(tau)] - g* L(tau)
(Dinkelbach's linearisation of the cost-rate ratio). Each extra cycle the
current engine runs saves g*, the cost a replacement would accrue in that
cycle. J is additive across engines, so fleet scheduling is a linear
assignment problem.

g* is obtained from the classic age-replacement policy on the training-set
run-to-failure lifetimes; the same policy doubles as the "fixed-interval
preventive maintenance" baseline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class CostParams:
    preventive_cost: float = 20_000
    failure_cost: float = 120_000
    downtime_cost_per_cycle: float = 5_000
    planned_downtime_cycles: float = 2.0
    unplanned_downtime_cycles: float = 10.0
    inspection_cost: float = 1_500
    inspection_interval_cycles: int = 20

    @property
    def preventive_total(self) -> float:
        return self.preventive_cost + self.planned_downtime_cycles * self.downtime_cost_per_cycle

    @property
    def failure_total(self) -> float:
        return self.failure_cost + self.unplanned_downtime_cycles * self.downtime_cost_per_cycle

    def validate(self) -> None:
        if min(self.preventive_cost, self.failure_cost, self.downtime_cost_per_cycle,
               self.inspection_cost, self.planned_downtime_cycles, self.unplanned_downtime_cycles) < 0:
            raise ValueError("Costs and downtimes must be non-negative.")
        if self.inspection_interval_cycles <= 0:
            raise ValueError("Inspection interval must be positive.")
        if self.failure_total <= self.preventive_total:
            raise ValueError(
                "Failure cost (incl. downtime) must exceed preventive cost, otherwise "
                "run-to-failure is trivially optimal."
            )

    def to_dict(self) -> dict:
        return asdict(self)


def expected_cost_curves(samples: np.ndarray, taus: np.ndarray, params: CostParams,
                         include_inspection: bool = True) -> dict[str, np.ndarray]:
    """Vectorised E[C(tau)], L(tau), P(fail before tau) for every tau."""
    T = np.asarray(samples, dtype=float)[:, None]
    tau = np.asarray(taus, dtype=float)[None, :]
    fail = T < tau
    p_fail = fail.mean(axis=0)
    run = np.minimum(T, tau)
    L = run.mean(axis=0)
    insp = (np.floor(run / params.inspection_interval_cycles).mean(axis=0)
            if include_inspection else np.zeros_like(L))
    cost = (1 - p_fail) * params.preventive_total + p_fail * params.failure_total \
        + params.inspection_cost * insp
    return {"p_fail": p_fail, "expected_cost": cost, "expected_cycles": L, "expected_inspections": insp}


def age_replacement_policy(lifetimes: np.ndarray, params: CostParams) -> dict:
    """Optimal fixed-age replacement for new engines (no condition monitoring).

    g(A) = [P(life >= A) C_p' + P(life < A) C_f'] / E[min(life, A)]
    """
    life = np.asarray(lifetimes, dtype=float)
    ages = np.arange(1, int(life.max()) + 2)
    curves = expected_cost_curves(life, ages, params, include_inspection=False)
    rate = curves["expected_cost"] / curves["expected_cycles"]
    i = int(np.argmin(rate))
    run_to_failure_rate = params.failure_total / life.mean()
    return {
        "optimal_age": int(ages[i]),
        "optimal_cost_rate": float(rate[i]),
        "failure_prob_at_optimal_age": float(curves["p_fail"][i]),
        "run_to_failure_cost_rate": float(run_to_failure_rate),
        "mean_life": float(life.mean()),
        "curve": {"age": ages[::5].tolist(), "cost_rate": rate[::5].round(3).tolist()},
    }


def excess_cost(curves: dict[str, np.ndarray], g_star: float) -> np.ndarray:
    return curves["expected_cost"] - g_star * curves["expected_cycles"]
