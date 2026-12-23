import { CalendarClock, Loader2, PiggyBank, ShieldAlert, SlidersHorizontal, Sparkles, Wrench, Zap } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  Bar, BarChart, CartesianGrid, Cell, ComposedChart, Legend, Line, LineChart, ReferenceDot, ReferenceLine, ResponsiveContainer,
  Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis,
} from "recharts";
import { api, type Constraints, type CostParams, type Plan, type ScheduleResult } from "../api";
import {
  axisProps, Card, Counter, ErrorState, Explain, gridProps, PageHeader, RiskBadge, Slider, Stat, tooltipStyle,
} from "../components/ui";
import { fmtInt, fmtMoney, fmtNum, fmtPct, MODEL_LABEL, RISK_COLORS, THEME } from "../lib/format";
import { useAppState } from "../state";

const DEFAULT_COST: CostParams = {
  preventive_cost: 20000,
  failure_cost: 120000,
  downtime_cost_per_cycle: 5000,
  planned_downtime_cycles: 2,
  unplanned_downtime_cycles: 10,
  inspection_cost: 1500,
  inspection_interval_cycles: 20,
};

const DEFAULT_CONSTRAINTS: Constraints = {
  max_maintenance_per_period: null,
  period_length_cycles: 5,
  planning_horizon_cycles: 150,
  blocked_periods: [],
  min_lead_cycles: 0,
};

const PRESETS: { id: string; label: string; cost?: Partial<CostParams>; cons?: Partial<Constraints> }[] = [
  { id: "balanced", label: "Balanced", cost: DEFAULT_COST, cons: DEFAULT_CONSTRAINTS },
  { id: "safety", label: "Safety-critical", cost: { failure_cost: 300000, unplanned_downtime_cycles: 20 } },
  { id: "lean", label: "Lean budget", cost: { preventive_cost: 35000, failure_cost: 90000 } },
  { id: "tight", label: "Tight workshop", cons: { max_maintenance_per_period: 2 } },
  { id: "parts", label: "Parts delay", cons: { min_lead_cycles: 15 } },
];

const ADVANCED: { key: keyof CostParams; label: string; step?: number }[] = [
  { key: "planned_downtime_cycles", label: "Planned downtime (cycles)", step: 0.5 },
  { key: "unplanned_downtime_cycles", label: "Unplanned downtime (cycles)", step: 0.5 },
  { key: "inspection_cost", label: "Inspection cost", step: 100 },
  { key: "inspection_interval_cycles", label: "Inspection interval (cycles)", step: 1 },
];

const POLICY_LABEL = { predictive: "Predictive (optimised)", fixed_age: "Fixed-age preventive", run_to_failure: "Run-to-failure" } as const;
const POLICY_COLOR = { predictive: THEME.ion, fixed_age: THEME.plasma, run_to_failure: THEME.alarm } as const;
const POLICIES = ["predictive", "fixed_age", "run_to_failure"] as const;

function PlanCurve({ plan }: { plan: Plan }) {
  const data = plan.curve.tau.map((t, i) => ({ tau: t, excess: plan.curve.excess_cost[i], pfail: plan.curve.p_fail[i] }));
  const sched = plan.scheduled_tau;
  const near = (t: number) => data.reduce((b, p) => (Math.abs(p.tau - t) < Math.abs(b.tau - t) ? p : b), data[0]);
  const opt = near(plan.optimal_tau);
  return (
    <div key={plan.unit} className="animate-rise">
      <div className="mb-2 flex flex-wrap items-center gap-3 text-xs">
        <Link to={`/engine/${plan.unit}`} className="font-display text-2xl font-semibold text-slate-50 hover:text-ion-300">#{plan.unit}</Link>
        <RiskBadge level={plan.risk_level} />
        <span className="text-slate-500">predicted RUL <b className="text-slate-200">{fmtNum(plan.predicted_rul, 0)}</b></span>
        <span className="text-slate-500">τ* <b className="text-ion-300">{plan.optimal_tau}</b></span>
        <span className="text-slate-500">scheduled <b className="text-plasma-300">{plan.deferred ? "after horizon" : plan.scheduled_tau}</b></span>
        {plan.true_rul != null && <span className="text-slate-500">actual RUL <b className="text-slate-200">{fmtNum(plan.true_rul, 0)}</b></span>}
      </div>
      <ResponsiveContainer width="100%" height={230}>
        <ComposedChart data={data} margin={{ right: 10 }}>
          <CartesianGrid {...gridProps} />
          <XAxis dataKey="tau" {...axisProps} label={{ value: "maintain in τ cycles", position: "insideBottom", offset: -2, fill: THEME.muted, fontSize: 11 }} />
          <YAxis yAxisId="c" {...axisProps} width={55} tickFormatter={(v) => fmtMoney(v)} />
          <YAxis yAxisId="p" orientation="right" {...axisProps} width={38} domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
          <Tooltip {...tooltipStyle} labelFormatter={(l) => `maintain at τ = ${l}`}
            formatter={(v: number, n: string) => (n === "P(fail first)" ? [fmtPct(v), n] : [fmtMoney(v, false), n])} />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          <Line yAxisId="c" dataKey="excess" name="Excess expected cost" stroke={THEME.ion} dot={false} strokeWidth={2} isAnimationActive={false} />
          <Line yAxisId="p" dataKey="pfail" name="P(fail first)" stroke={THEME.alarm} dot={false} strokeDasharray="4 3" isAnimationActive={false} />
          <ReferenceDot yAxisId="c" x={opt.tau} y={opt.excess} r={6} fill={THEME.ion} stroke="#fff" strokeWidth={2} />
          {sched != null && sched !== opt.tau && <ReferenceLine yAxisId="c" x={near(sched).tau} stroke={THEME.plasma} strokeDasharray="4 4"
            label={{ value: "scheduled", fill: THEME.plasma, fontSize: 10, position: "top" }} />}
          {plan.true_rul != null && plan.true_rul <= data[data.length - 1].tau && (
            <ReferenceLine yAxisId="c" x={near(plan.true_rul).tau} stroke="#94a3b8" strokeDasharray="2 4"
              label={{ value: "actual failure", fill: "#94a3b8", fontSize: 10, position: "insideTopLeft" }} />
          )}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

export default function SchedulePage() {
  const { subset, model } = useAppState();
  const navigate = useNavigate();
  const [cost, setCost] = useState(DEFAULT_COST);
  const [cons, setCons] = useState(DEFAULT_CONSTRAINTS);
  const [blocked, setBlocked] = useState("");
  const [result, setResult] = useState<ScheduleResult | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const [running, setRunning] = useState(false);
  const [auto, setAuto] = useState(true);
  const [preset, setPreset] = useState("balanced");
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  const reqId = useRef(0);

  const run = async () => {
    const id = ++reqId.current;
    setRunning(true);
    setError(null);
    try {
      const blocked_periods = blocked.split(/[,\s]+/).filter(Boolean).map(Number).filter((n) => Number.isInteger(n) && n >= 0);
      const r = await api.schedule(subset, { model, cost, constraints: { ...cons, blocked_periods } });
      if (id === reqId.current) setResult(r);
    } catch (e) {
      if (id === reqId.current) setError(e as Error);
    } finally {
      if (id === reqId.current) setRunning(false);
    }
  };

  useEffect(() => {
    if (!auto) return;
    const t = setTimeout(run, result ? 650 : 0);
    return () => clearTimeout(t);
  }, [cost, cons, blocked, auto, subset, model]);

  const applyPreset = (p: (typeof PRESETS)[number]) => {
    setPreset(p.id);
    setCost({ ...DEFAULT_COST, ...p.cost });
    setCons({ ...DEFAULT_CONSTRAINTS, ...p.cons });
  };
  const setC = (k: keyof CostParams, v: number) => { setPreset("custom"); setCost((c) => ({ ...c, [k]: v })); };
  const setK = <K extends keyof Constraints>(k: K, v: Constraints[K]) => { setPreset("custom"); setCons((c) => ({ ...c, [k]: v })); };

  const bt = result?.backtest;
  const sortedPlans = result ? [...result.plans].sort((a, b) => (a.scheduled_tau ?? 1e9) - (b.scheduled_tau ?? 1e9) || a.predicted_rul - b.predicted_rul) : [];
  const selectedPlan = result?.plans.find((p) => p.unit === selected) ?? sortedPlans[0] ?? null;
  const horizon = result?.constraints.planning_horizon_cycles ?? cons.planning_horizon_cycles;
  const timeline = sortedPlans.map((p, i) => ({
    x: p.deferred ? horizon + 8 : p.scheduled_tau, y: i, unit: p.unit, level: p.risk_level, rul: p.true_rul, deferred: p.deferred,
  }));

  return (
    <>
      <PageHeader
        eyebrow={`Mission planner · ${subset}`}
        title={<>When should each engine <span className="grad-text">go to the shop?</span></>}
        description="Each engine's failure-time distribution becomes the maintenance time that minimises expected cost; an exact optimiser then fits engines into workshop slots. Savings are measured against NASA's ground-truth failure times."
        actions={
          <div className="flex items-center gap-3">
            {running && <span className="inline-flex items-center gap-1.5 text-xs text-ion-300"><Loader2 className="h-3.5 w-3.5 animate-spin" /> optimising</span>}
            <button onClick={() => setAuto(!auto)} className={auto ? "chip-on" : "chip-off"} title="Re-optimise automatically when parameters change">
              <Zap className="h-3.5 w-3.5" /> Live re-optimise {auto ? "on" : "off"}
            </button>
          </div>
        }
      />

      <div className="grid gap-4 xl:grid-cols-[340px_1fr]">
        <div className="flex flex-col gap-4 xl:sticky xl:top-20 xl:self-start">
          <Card title="Scenario" icon={<Sparkles className="h-4 w-4" />} subtitle="Start from a preset, then fine-tune">
            <div className="flex flex-wrap gap-1.5">
              {PRESETS.map((p) => (
                <button key={p.id} onClick={() => applyPreset(p)} className={preset === p.id ? "chip-on" : "chip-off"}>{p.label}</button>
              ))}
              {preset === "custom" && <span className="chip border-plasma-400/40 bg-plasma-400/10 text-plasma-200">Custom</span>}
            </div>
          </Card>

          <Card title="Economics" icon={<PiggyBank className="h-4 w-4" />} subtitle="Consistent currency units">
            <div className="space-y-4">
              <Slider label="Preventive maintenance" value={cost.preventive_cost} min={2000} max={80000} step={1000}
                onChange={(v) => setC("preventive_cost", v)} format={(v) => fmtMoney(v, false)} />
              <Slider label="Unexpected failure" value={cost.failure_cost} min={30000} max={500000} step={5000}
                onChange={(v) => setC("failure_cost", v)} format={(v) => fmtMoney(v, false)} />
              <Slider label="Downtime per cycle" value={cost.downtime_cost_per_cycle} min={0} max={20000} step={500}
                onChange={(v) => setC("downtime_cost_per_cycle", v)} format={(v) => fmtMoney(v, false)} />
              <div className="rounded-xl border border-line/[0.06] bg-ion-400/[0.06] p-3 text-xs text-slate-400">
                A failure costs <b className="text-alarm-300">{fmtNum(
                  (cost.failure_cost + cost.downtime_cost_per_cycle * cost.unplanned_downtime_cycles) /
                  Math.max(1, cost.preventive_cost + cost.downtime_cost_per_cycle * cost.planned_downtime_cycles), 1)}×</b> a planned visit, including downtime.
              </div>
              <button className="text-xs text-plasma-300 hover:text-plasma-200" onClick={() => setShowAdvanced(!showAdvanced)}>
                {showAdvanced ? "− Hide" : "+ Show"} downtime & inspection settings
              </button>
              {showAdvanced && (
                <div className="grid animate-rise grid-cols-2 gap-3">
                  {ADVANCED.map((f) => (
                    <label key={f.key}>
                      <span className="label">{f.label}</span>
                      <input type="number" className="input" min={0} step={f.step} value={cost[f.key]}
                        onChange={(e) => setC(f.key, Number(e.target.value))} />
                    </label>
                  ))}
                </div>
              )}
            </div>
          </Card>

          <Card title="Workshop constraints" icon={<SlidersHorizontal className="h-4 w-4" />}>
            <div className="space-y-4">
              <div>
                <div className="mb-1.5 flex items-center justify-between">
                  <span className="label mb-0">Capacity per period</span>
                  <button className={cons.max_maintenance_per_period == null ? "chip-on py-0.5" : "chip-off py-0.5"}
                    onClick={() => setK("max_maintenance_per_period", cons.max_maintenance_per_period == null ? (result?.constraints.max_maintenance_per_period ?? 5) : null)}>
                    auto (5% of fleet)
                  </button>
                </div>
                {cons.max_maintenance_per_period != null && (
                  <Slider label="Engines per period" value={cons.max_maintenance_per_period} min={1} max={30}
                    onChange={(v) => setK("max_maintenance_per_period", v)} />
                )}
              </div>
              <Slider label="Period length" value={cons.period_length_cycles} min={1} max={20} onChange={(v) => setK("period_length_cycles", v)} format={(v) => `${v} cycles`} />
              <Slider label="Planning horizon" value={cons.planning_horizon_cycles} min={30} max={300} step={10} onChange={(v) => setK("planning_horizon_cycles", v)} format={(v) => `${v} cycles`} />
              <Slider label="Parts lead time" value={cons.min_lead_cycles} min={0} max={50} onChange={(v) => setK("min_lead_cycles", v)} format={(v) => `${v} cycles`} />
              <label className="block">
                <span className="label">Blocked periods (e.g. 2, 3)</span>
                <input className="input" value={blocked} placeholder="none" onChange={(e) => { setPreset("custom"); setBlocked(e.target.value); }} />
              </label>
              {!auto && (
                <button className="btn-primary w-full justify-center" onClick={run} disabled={running}>
                  {running ? <Loader2 className="h-4 w-4 animate-spin" /> : <CalendarClock className="h-4 w-4" />}
                  {running ? "Optimising…" : "Optimise schedule"}
                </button>
              )}
            </div>
          </Card>
        </div>

        <div className={`flex min-w-0 flex-col gap-4 transition-opacity duration-300 ${running && result ? "opacity-60" : ""}`}>
          {error && <ErrorState error={error} />}
          {!result && !error && (
            <Card>
              <div className="flex flex-col items-center gap-3 py-16 text-center text-sm text-slate-400">
                <Loader2 className="h-6 w-6 animate-spin text-ion-400" />
                Optimising the {model ? MODEL_LABEL[model] : "champion"} model's fleet plan…
              </div>
            </Card>
          )}
          {result && (
            <>
              <div className="stat-grid">
                <Stat label="Saved vs run-to-failure" icon={<PiggyBank className="h-4 w-4" />}
                  value={<Counter value={bt?.savings_vs_run_to_failure.savings_over_backtest} format={(v) => fmtMoney(v)} />}
                  tone={(bt?.savings_vs_run_to_failure.relative_reduction ?? 0) > 0 ? "good" : "bad"}
                  hint={`${fmtPct(bt?.savings_vs_run_to_failure.relative_reduction)} lower cost per operating cycle`} />
                <Stat delay={60} label="Saved vs fixed-age PM" icon={<PiggyBank className="h-4 w-4" />}
                  value={<Counter value={bt?.savings_vs_fixed_age.savings_over_backtest} format={(v) => fmtMoney(v)} />}
                  tone={(bt?.savings_vs_fixed_age.relative_reduction ?? 0) > 0 ? "info" : "bad"}
                  hint={`${fmtPct(bt?.savings_vs_fixed_age.relative_reduction)} lower cost per operating cycle`} />
                <Stat delay={120} label="Failures (backtest)" icon={<ShieldAlert className="h-4 w-4" />}
                  value={<><Counter value={bt?.policies.predictive.failures} /><span className="text-base text-slate-500"> / {bt?.n_engines ?? "–"}</span></>}
                  tone={(bt?.policies.predictive.failures ?? 0) > 0 ? "warn" : "good"}
                  hint={`run-to-failure: ${bt?.policies.run_to_failure.failures} · fixed-age: ${bt?.policies.fixed_age.failures}`} />
                <Stat delay={180} label="Deferred past horizon" icon={<Wrench className="h-4 w-4" />}
                  value={<Counter value={result.n_deferred} />} tone={result.n_deferred ? "warn" : "default"}
                  hint={`capacity ${result.constraints.max_maintenance_per_period} per ${result.constraints.period_length_cycles} cycles`} />
              </div>

              <div id="plan-explorer" className="grid gap-4 2xl:grid-cols-[1.1fr_1fr]">
                <Card title="Maintenance timeline" subtitle="Each dot is an engine at its scheduled slot · click one to explore its cost curve">
                  <ResponsiveContainer width="100%" height={300}>
                    <ScatterChart margin={{ right: 10 }}>
                      <CartesianGrid {...gridProps} />
                      <XAxis type="number" dataKey="x" {...axisProps} domain={[0, horizon + 12]}
                        ticks={[...Array.from({ length: Math.floor(horizon / 25) + 1 }, (_, i) => i * 25), horizon + 8]}
                        label={{ value: "cycles from now", position: "insideBottom", offset: -2, fill: THEME.muted, fontSize: 11 }}
                        tickFormatter={(v) => (v > horizon ? "later" : String(v))} />
                      <YAxis type="number" dataKey="y" hide reversed />
                      <ZAxis range={[44, 44]} />
                      <ReferenceLine x={horizon} stroke={THEME.solar} strokeDasharray="4 4" label={{ value: "horizon", fill: THEME.solar, fontSize: 10, position: "top" }} />
                      <Tooltip {...tooltipStyle} cursor={false}
                        content={({ payload }) => {
                          const d = payload?.[0]?.payload as (typeof timeline)[number] | undefined;
                          if (!d) return null;
                          return (
                            <div className="rounded-xl border border-ion-400/25 bg-ink-900/95 px-3 py-2 text-xs">
                              <div className="font-semibold text-slate-100">Engine #{d.unit}</div>
                              <div className="text-slate-400">{d.deferred ? "deferred past horizon" : `maintain in ${d.x} cycles`}</div>
                              {d.rul != null && <div className="text-slate-500">actual RUL {d.rul}</div>}
                            </div>
                          );
                        }} />
                      <Scatter data={timeline} cursor="pointer" onClick={(d: { unit: number }) => setSelected(d.unit)}>
                        {timeline.map((d) => (
                          <Cell key={d.unit} fill={RISK_COLORS[d.level]} fillOpacity={selectedPlan?.unit === d.unit ? 1 : 0.75}
                            stroke={selectedPlan?.unit === d.unit ? "#1b2652" : "none"} strokeWidth={2} />
                        ))}
                      </Scatter>
                    </ScatterChart>
                  </ResponsiveContainer>
                </Card>
                <Card title="Why this slot? Engine cost curve" subtitle="Expected excess cost and failure risk for every possible maintenance time">
                  {selectedPlan && <PlanCurve plan={selectedPlan} />}
                  <Explain>
                    The optimiser picks τ* at the bottom of the teal curve: maintaining earlier wastes useful life,
                    later risks an expensive failure (red dashed). If the workshop is full, the engine moves to the
                    nearest free slot — the violet "scheduled" line.
                  </Explain>
                </Card>
              </div>

              <div className="grid gap-4 2xl:grid-cols-2">
                <Card title="Policy comparison · cost per operating cycle" subtitle={`Backtest on ${bt?.n_engines} engines with ground-truth failure times`}>
                  {bt && (
                    <>
                      <ResponsiveContainer width="100%" height={210}>
                        <BarChart data={POLICIES.map((p) => ({ policy: POLICY_LABEL[p], key: p, backtest: bt.policies[p].cost_per_cycle, expected: result.expected[p].cost_per_cycle }))}>
                          <CartesianGrid {...gridProps} vertical={false} />
                          <XAxis dataKey="policy" {...axisProps} />
                          <YAxis {...axisProps} width={55} tickFormatter={(v) => fmtMoney(v)} />
                          <Tooltip {...tooltipStyle} formatter={(v: number) => fmtMoney(v, false)} />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="backtest" name="Backtest (actual outcomes)" fill={THEME.ion} radius={[6, 6, 0, 0]}>
                            {POLICIES.map((p) => <Cell key={p} fill={POLICY_COLOR[p]} />)}
                          </Bar>
                          <Bar dataKey="expected" name="Model-expected" fill="#c3cbe3" radius={[6, 6, 0, 0]} />
                        </BarChart>
                      </ResponsiveContainer>
                      <table className="mt-3 w-full text-xs">
                        <thead><tr className="text-slate-500"><th className="py-1 text-left">Policy</th><th className="text-right">Failures</th><th className="text-right">Preventive</th><th className="text-right">Total cost</th><th className="text-right">Cycles flown</th><th className="text-right">Unused life</th></tr></thead>
                        <tbody>
                          {POLICIES.map((p) => (
                            <tr key={p} className="border-t border-line/[0.05]">
                              <td className="py-1.5" style={{ color: POLICY_COLOR[p] }}>{POLICY_LABEL[p]}</td>
                              <td className="text-right tabular-nums">{bt.policies[p].failures}</td>
                              <td className="text-right tabular-nums">{bt.policies[p].preventive_actions}</td>
                              <td className="text-right tabular-nums">{fmtMoney(bt.policies[p].total_cost)}</td>
                              <td className="text-right tabular-nums">{fmtInt(bt.policies[p].operating_cycles)}</td>
                              <td className="text-right tabular-nums">{fmtInt(bt.policies[p].wasted_life_cycles)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </>
                  )}
                  <Explain>
                    Each policy runs engines for a different number of cycles, so they are compared on <b>cost per
                    operating cycle</b>; savings apply that difference to the cycles flown under the recommended plan.
                    Inspection costs are charged only to the predictive policy. The fixed-age baseline maintains every
                    engine at the age (A* = {result.age_replacement.optimal_age} cycles) that is optimal from training lifetimes.
                  </Explain>
                </Card>

                <Card title="Workshop load per period" subtitle={`Solver: ${result.solver.method}`}>
                  <ResponsiveContainer width="100%" height={260}>
                    <BarChart data={result.period_load.map((p) => ({ ...p, label: `${p.start_cycle}` }))}>
                      <CartesianGrid {...gridProps} vertical={false} />
                      <XAxis dataKey="label" {...axisProps} label={{ value: "cycles from now", position: "insideBottom", offset: -2, fill: THEME.muted, fontSize: 11 }} />
                      <YAxis {...axisProps} width={30} allowDecimals={false} />
                      <Tooltip {...tooltipStyle} labelFormatter={(l) => `period starting at cycle ${l}`} />
                      <ReferenceLine y={result.constraints.max_maintenance_per_period} stroke={THEME.flare} strokeDasharray="4 4"
                        label={{ value: "capacity", fill: THEME.flare, fontSize: 10, position: "right" }} />
                      <Bar dataKey="count" name="engines maintained" radius={[4, 4, 0, 0]}>
                        {result.period_load.map((p) => (
                          <Cell key={p.period} fill={p.blocked ? "#c3cbe3" : p.count >= result.constraints.max_maintenance_per_period ? THEME.flare : THEME.ion} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                  <Explain>
                    The optimiser minimises the fleet's total excess expected cost subject to one slot per engine and at
                    most {result.constraints.max_maintenance_per_period} engines per period. Orange bars are at capacity;
                    when capacity binds, engines with the least to lose are pushed later or past the horizon.
                  </Explain>
                </Card>
              </div>

              <Card title="Fixed-age baseline · cost rate vs replacement age" subtitle="Classic age-replacement curve from training run-to-failure lifetimes">
                <ResponsiveContainer width="100%" height={200}>
                  <LineChart data={result.age_replacement.curve.age.map((a, i) => ({ age: a, rate: result.age_replacement.curve.cost_rate[i] }))}>
                    <CartesianGrid {...gridProps} />
                    <XAxis dataKey="age" {...axisProps} />
                    <YAxis {...axisProps} width={55} domain={[0, (dataMax: number) => Math.min(dataMax, result.age_replacement.optimal_cost_rate * 6)]}
                      allowDataOverflow tickFormatter={(v) => fmtMoney(v)} />
                    <Tooltip {...tooltipStyle} formatter={(v: number) => [fmtMoney(v, false), "cost / cycle"]} labelFormatter={(l) => `replace at age ${l}`} />
                    <ReferenceLine x={Math.round(result.age_replacement.optimal_age / 5) * 5 + 1} stroke={THEME.ion} strokeDasharray="4 4"
                      label={{ value: `A* = ${result.age_replacement.optimal_age}`, fill: THEME.ion, fontSize: 10, position: "top" }} />
                    <Line dataKey="rate" stroke={THEME.plasma} dot={false} strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
                <Explain>
                  Optimal long-run cost per cycle without condition monitoring is {fmtMoney(result.age_replacement.optimal_cost_rate, false)} (vs {fmtMoney(result.age_replacement.run_to_failure_cost_rate, false)} for run-to-failure).
                  This rate (g*) is also the value of one extra cycle of engine life in the predictive objective
                  J(τ) = E[cost(τ)] − g*·E[cycles run(τ)].
                </Explain>
              </Card>

              <Card title="Recommended maintenance plan" subtitle="Sorted by scheduled time · click a row to inspect its cost curve, double-click to open the engine">
                <div className="max-h-[480px] overflow-auto">
                  <table className="w-full">
                    <thead className="sticky top-0 z-10 bg-ink-900/95 backdrop-blur">
                      <tr className="border-b border-line/[0.06]">
                        <th className="th">Unit</th><th className="th">Risk</th><th className="th">Pred. RUL</th>
                        <th className="th">Optimal τ*</th><th className="th">Scheduled</th><th className="th">Capacity delay</th>
                        <th className="th">P(fail first)</th><th className="th">Expected cost</th><th className="th">Actual RUL</th>
                      </tr>
                    </thead>
                    <tbody>
                      {sortedPlans.map((p) => {
                        const failsFirst = p.true_rul != null && p.scheduled_tau != null && p.true_rul < p.scheduled_tau;
                        const isSel = selectedPlan?.unit === p.unit;
                        return (
                          <tr key={p.unit} onClick={() => { setSelected(p.unit); document.getElementById("plan-explorer")?.scrollIntoView({ behavior: "smooth", block: "center" }); }}
                            onDoubleClick={() => navigate(`/engine/${p.unit}`)}
                            className={`row-hover ${isSel ? "bg-ion-400/[0.08]" : ""}`}>
                            <td className="td font-mono text-ion-300">#{p.unit}</td>
                            <td className="td"><RiskBadge level={p.risk_level} /></td>
                            <td className="td tabular-nums">{fmtNum(p.predicted_rul)}</td>
                            <td className="td tabular-nums">{p.optimal_tau}</td>
                            <td className="td tabular-nums">{p.deferred ? <span className="text-solar-400">after horizon</span> : `in ${p.scheduled_tau} cycles`}</td>
                            <td className="td tabular-nums">{p.capacity_delay ? <span className="text-flare-400">+{p.capacity_delay}</span> : "–"}</td>
                            <td className="td tabular-nums">{fmtPct(p.p_fail_before_maintenance)}</td>
                            <td className="td tabular-nums">{fmtMoney(p.expected_cost)}</td>
                            <td className={`td tabular-nums ${failsFirst ? "text-alarm-400" : "text-slate-400"}`}>
                              {fmtNum(p.true_rul, 0)}{failsFirst ? " (fails first)" : ""}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </Card>
            </>
          )}
        </div>
      </div>
    </>
  );
}
