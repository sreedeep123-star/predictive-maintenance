"""Business-impact evaluation of maintenance policies.

Two complementary views:

1. Backtest (ground truth). The C-MAPSS test set comes with each engine's
   true remaining life. Each policy commits to a maintenance time tau; if the
   true RUL is below tau the engine fails (corrective cost, runs true RUL
   cycles), otherwise it is maintained (preventive cost, runs tau cycles).
   Policies run engines for different numbers of cycles, so they are compared
   on cost per operating cycle, and savings are that rate difference applied
   to the cycles flown under the recommended policy.

2. Expected (model-based). Same comparison using each engine's predicted
   life distribution - what the organisation would forecast without
   ground truth.

Baselines:
  - Run-to-failure (reactive): maintain only when the engine breaks.
  - Fixed-age preventive: maintain every engine at the optimal fixed age A*
    computed from training lifetimes (no condition monitoring).
Condition-monitoring inspection cost is charged to the predictive policy only.
"""

from __future__ import annotations

import numpy as np

from pm_engine.scheduling.cost_model import CostParams, expected_cost_curves


def _policy_outcome(tau: np.ndarray, true_rul: np.ndarray, params: CostParams,
                    inspections: bool) -> dict:
    fail = true_rul < tau
    cycles = np.where(fail, true_rul, tau)
    cost = np.where(fail, params.failure_total, params.preventive_total)
    if inspections:
        cost = cost + params.inspection_cost * np.floor(cycles / params.inspection_interval_cycles)
    total_cost, total_cycles = float(cost.sum()), float(cycles.sum())
    return {
        "failures": int(fail.sum()),
        "preventive_actions": int((~fail).sum()),
        "total_cost": total_cost,
        "operating_cycles": total_cycles,
        "cost_per_cycle": total_cost / total_cycles if total_cycles > 0 else float("inf"),
        "wasted_life_cycles": float(np.where(fail, 0.0, true_rul - tau).sum()),
    }


def _committed_tau(plan: dict, horizon: int) -> float:
    """Deferred engines cannot be maintained before the horizon ends; they are
    assumed to be maintained at their optimum or the horizon, whichever is later."""
    if plan["scheduled_tau"] is not None:
        return float(plan["scheduled_tau"])
    return float(max(plan["optimal_tau"], horizon))


def backtest(
    plans: list[dict],
    fixed_age: int,
    params: CostParams,
    horizon: int,
) -> dict | None:
    rows = [p for p in plans if p.get("true_rul") is not None]
    if not rows:
        return None
    true_rul = np.array([p["true_rul"] for p in rows], dtype=float)
    current = np.array([p["current_cycle"] for p in rows], dtype=float)
    tau_pred = np.array([_committed_tau(p, horizon) for p in rows], dtype=float)
    tau_fixed = np.maximum(fixed_age - current, 0.0)
    tau_rtf = np.full_like(true_rul, np.inf)

    predictive = _policy_outcome(tau_pred, true_rul, params, inspections=True)
    fixed = _policy_outcome(tau_fixed, true_rul, params, inspections=False)
    rtf = _policy_outcome(tau_rtf, true_rul, params, inspections=False)

    def savings(base: dict) -> dict:
        rate_diff = base["cost_per_cycle"] - predictive["cost_per_cycle"]
        return {
            "cost_per_cycle_reduction": rate_diff,
            "relative_reduction": rate_diff / base["cost_per_cycle"] if base["cost_per_cycle"] else 0.0,
            "savings_over_backtest": rate_diff * predictive["operating_cycles"],
        }

    return {
        "n_engines": len(rows),
        "policies": {"predictive": predictive, "fixed_age": fixed, "run_to_failure": rtf},
        "savings_vs_run_to_failure": savings(rtf),
        "savings_vs_fixed_age": savings(fixed),
    }


def expected_comparison(
    plans: list[dict],
    life_samples: dict[int, np.ndarray],
    fixed_age: int,
    params: CostParams,
    horizon: int,
) -> dict:
    """Model-based expected cost per cycle for each policy over the fleet."""
    agg = {k: {"cost": 0.0, "cycles": 0.0, "failures": 0.0}
           for k in ("predictive", "fixed_age", "run_to_failure")}
    for p in plans:
        s = life_samples[p["unit"]]
        taus = {
            "predictive": _committed_tau(p, horizon),
            "fixed_age": max(fixed_age - p["current_cycle"], 0),
            "run_to_failure": float(s.max()) + 1.0,
        }
        for k, tau in taus.items():
            c = expected_cost_curves(s, np.array([tau]), params, include_inspection=(k == "predictive"))
            agg[k]["cost"] += float(c["expected_cost"][0])
            agg[k]["cycles"] += float(c["expected_cycles"][0])
            agg[k]["failures"] += float(c["p_fail"][0])
    out = {}
    for k, v in agg.items():
        out[k] = {
            "expected_cost": v["cost"],
            "expected_cycles": v["cycles"],
            "expected_failures": v["failures"],
            "cost_per_cycle": v["cost"] / v["cycles"] if v["cycles"] else float("inf"),
        }
    pr = out["predictive"]
    for base in ("run_to_failure", "fixed_age"):
        diff = out[base]["cost_per_cycle"] - pr["cost_per_cycle"]
        out[f"savings_vs_{base}"] = {
            "cost_per_cycle_reduction": diff,
            "relative_reduction": diff / out[base]["cost_per_cycle"] if out[base]["cost_per_cycle"] else 0.0,
            "expected_savings": diff * pr["expected_cycles"],
        }
    return out
