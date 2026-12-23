import { AlertOctagon, ArrowDownUp, Clock, Cpu, LayoutGrid, Plane, Search, Table2 } from "lucide-react";
import { useMemo, useState, type ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import {
  CartesianGrid, Cell, Pie, PieChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis,
} from "recharts";
import { api, type FleetEngine, type RiskLevel } from "../api";
import {
  axisProps, Card, Counter, ErrorState, Explain, gridProps, Loading, PageHeader, RiskBadge, Segmented, Stat, tooltipStyle,
} from "../components/ui";
import { fmtNum, fmtPct, MODEL_COLORS, MODEL_LABEL, RISK_COLORS, THEME } from "../lib/format";
import { useAsync } from "../lib/useAsync";
import { useAppState } from "../state";

const LEVELS: RiskLevel[] = ["critical", "high", "medium", "low"];
const HORIZONS = [10, 20, 30, 50] as const;
type Horizon = (typeof HORIZONS)[number];
type SortKey = "risk" | "unit" | "predicted_rul" | "safe" | "last_cycle" | "true_rul";

/** Same thresholds the backend uses for the 30-cycle risk level, applied to the chosen horizon. */
function levelFor(p: number): RiskLevel {
  return p >= 0.5 ? "critical" : p >= 0.2 ? "high" : p >= 0.05 ? "medium" : "low";
}

function EngineTile({ e, p, level, cap, active, onHover, onOpen }: {
  e: FleetEngine; p: number; level: RiskLevel; cap: number; active: boolean;
  onHover: () => void; onOpen: () => void;
}) {
  const color = RISK_COLORS[level];
  const frac = Math.max(0.02, Math.min(1, e.predicted_rul / cap));
  const r = 15;
  const c = 2 * Math.PI * r;
  return (
    <button onMouseEnter={onHover} onFocus={onHover} onClick={onOpen}
      className={`group relative flex flex-col items-center rounded-xl border p-1.5 transition-all duration-200 hover:z-10 hover:-translate-y-0.5 hover:scale-110 ${
        active ? "border-line/30 bg-line/[0.06]" : "border-line/[0.04] bg-ink-950/40 hover:border-line/20"}`}
      style={{ boxShadow: active || level === "critical" ? `0 0 18px -6px ${color}` : undefined }}>
      <svg width="40" height="40" viewBox="0 0 40 40">
        <circle cx="20" cy="20" r={r} fill="none" stroke={THEME.grid} strokeWidth="4" />
        <circle cx="20" cy="20" r={r} fill="none" stroke={color} strokeWidth="4" strokeLinecap="round"
          strokeDasharray={`${c * frac} ${c}`} transform="rotate(-90 20 20)" style={{ transition: "stroke-dasharray .6s, stroke .4s" }} />
        <text x="20" y="23.5" textAnchor="middle" className="fill-slate-200 font-mono" fontSize="9.5">{e.unit}</text>
      </svg>
      <span className="mt-0.5 font-mono text-[9px] tabular-nums" style={{ color: p >= 0.05 ? color : "#64748b" }}>
        {p >= 0.995 ? "99%" : `${Math.round(p * 100)}%`}
      </span>
      {level === "critical" && <span className="absolute right-1 top-1 h-1.5 w-1.5 animate-pulse rounded-full" style={{ background: color }} />}
    </button>
  );
}

function Inspector({ e, horizon, onOpen }: { e: FleetEngine | null; horizon: Horizon; onOpen: (u: number) => void }) {
  if (!e) {
    return <div className="flex h-full min-h-[300px] items-center justify-center text-center text-sm text-slate-500">
      Hover an engine to inspect it.<br />Click to open its full diagnosis.
    </div>;
  }
  const level = levelFor(e.risk.failure_prob[String(horizon)]);
  const color = RISK_COLORS[level];
  return (
    <div key={e.unit} className="animate-rise">
      <div className="flex items-center justify-between">
        <div>
          <div className="font-mono text-[10px] uppercase tracking-[0.2em] text-slate-500">Engine</div>
          <div className="font-display text-4xl font-semibold text-slate-50">#{e.unit}</div>
        </div>
        <RiskBadge level={level} />
      </div>
      <div className="mt-4 grid grid-cols-2 gap-3 text-sm">
        <div className="rounded-xl bg-line/[0.03] p-3">
          <div className="label">Predicted RUL</div>
          <div className="font-display text-2xl font-semibold" style={{ color }}>{fmtNum(e.predicted_rul, 0)}<span className="ml-1 text-xs text-slate-500">cyc</span></div>
        </div>
        <div className="rounded-xl bg-line/[0.03] p-3">
          <div className="label">Safe cycles</div>
          <div className="font-display text-2xl font-semibold text-solar-400">{fmtNum(e.risk.safe_operating_cycles, 0)}</div>
        </div>
      </div>
      <div className="mt-4">
        <div className="label">90% remaining-life band</div>
        <div className="relative mt-2 h-2.5 rounded-full bg-ink-800">
          <div className="absolute h-full rounded-full opacity-50" style={{
            left: `${Math.min(100, (e.risk.rul_p05 / 200) * 100)}%`,
            width: `${Math.max(1, Math.min(100, ((e.risk.rul_p95 - e.risk.rul_p05) / 200) * 100))}%`, background: color,
          }} />
          <div className="absolute -top-1 w-1 rounded-full bg-slate-100 shadow-[0_1px_6px_rgba(26,42,102,0.6)] ring-2 ring-white" style={{ left: `${Math.min(100, (e.predicted_rul / 200) * 100)}%`, height: 18 }} />
        </div>
        <div className="mt-1 flex justify-between font-mono text-[10px] text-slate-500">
          <span>{fmtNum(e.risk.rul_p05, 0)}</span><span>0 ─ 200 cycles</span><span>{fmtNum(e.risk.rul_p95, 0)}</span>
        </div>
      </div>
      <div className="mt-4">
        <div className="label">Failure probability by horizon</div>
        <div className="mt-2 space-y-1.5">
          {HORIZONS.map((h) => {
            const p = e.risk.failure_prob[String(h)];
            return (
              <div key={h} className={`flex items-center gap-2 text-xs ${h === horizon ? "text-slate-100" : "text-slate-500"}`}>
                <span className="w-16 whitespace-nowrap font-mono">≤ {h} cyc</span>
                <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-ink-800">
                  <div className="h-full rounded-full transition-all duration-500" style={{ width: `${p * 100}%`, background: RISK_COLORS[levelFor(p)] }} />
                </div>
                <span className="w-12 text-right font-mono tabular-nums">{fmtPct(p, 0)}</span>
              </div>
            );
          })}
        </div>
      </div>
      <div className="mt-4 flex gap-2 text-xs">
        {(["lightgbm", "lstm"] as const).map((m) => (
          <div key={m} className="flex-1 rounded-lg border border-line/[0.06] px-2.5 py-1.5">
            <span style={{ color: MODEL_COLORS[m] }}>{MODEL_LABEL[m]}</span>
            <span className="float-right font-mono text-slate-300">{fmtNum(e.predictions[m], 0)}</span>
          </div>
        ))}
      </div>
      <button className="btn-primary mt-4 w-full justify-center" onClick={() => onOpen(e.unit)}>Open full diagnosis →</button>
    </div>
  );
}

export default function FleetPage() {
  const { subset, model } = useAppState();
  const { data, error, loading } = useAsync(() => api.fleet(subset, model), [subset, model]);
  const [filter, setFilter] = useState<RiskLevel | "all">("all");
  const [horizon, setHorizon] = useState<Horizon>(30);
  const [query, setQuery] = useState("");
  const [view, setView] = useState<"grid" | "table">("grid");
  const [sort, setSort] = useState<{ key: SortKey; dir: 1 | -1 }>({ key: "risk", dir: 1 });
  const [hovered, setHovered] = useState<number | null>(null);
  const navigate = useNavigate();
  const open = (u: number) => navigate(`/engine/${u}`);

  const pAt = (e: FleetEngine) => e.risk.failure_prob[String(horizon)];

  const engines = useMemo(() => {
    if (!data) return [];
    const q = query.trim().replace("#", "");
    const list = data.engines.filter((e) =>
      (filter === "all" || levelFor(e.risk.failure_prob[String(horizon)]) === filter) && (!q || String(e.unit).includes(q)));
    const key: Record<SortKey, (e: FleetEngine) => number> = {
      risk: (e) => -e.risk.failure_prob[String(horizon)] * 1e4 + e.predicted_rul,
      unit: (e) => e.unit,
      predicted_rul: (e) => e.predicted_rul,
      safe: (e) => e.risk.safe_operating_cycles,
      last_cycle: (e) => e.last_cycle,
      true_rul: (e) => e.true_rul ?? Infinity,
    };
    return [...list].sort((a, b) => sort.dir * (key[sort.key](a) - key[sort.key](b)));
  }, [data, filter, sort, horizon, query]);

  if (loading) return <Loading label="Scanning fleet" />;
  if (error || !data) return <ErrorState error={error ?? new Error("No data")} />;

  const all = data.engines;
  const counts = LEVELS.reduce((acc, l) => ({ ...acc, [l]: all.filter((e) => levelFor(pAt(e)) === l).length }), {} as Record<RiskLevel, number>);
  const avgRul = all.reduce((s, e) => s + e.predicted_rul, 0) / all.length;
  const atRisk = counts.critical + counts.high;
  const expectedFailures = all.reduce((s, e) => s + pAt(e), 0);
  const scatter = all.filter((e) => e.true_rul != null).map((e) => ({
    true: e.true_rul, pred: e.predicted_rul, unit: e.unit, level: levelFor(pAt(e)),
  }));
  const hoveredEngine = all.find((e) => e.unit === hovered) ?? engines[0] ?? null;
  const cap = Math.max(125, ...all.map((e) => e.predicted_rul));
  const toggleSort = (key: SortKey) => setSort((s) => ({ key, dir: s.key === key ? (s.dir === 1 ? -1 : 1) : 1 }));
  const Th = ({ k, children }: { k?: SortKey; children: ReactNode }) => (
    <th className={`th ${k ? "cursor-pointer select-none hover:text-ion-300" : ""}`} onClick={() => k && toggleSort(k)}>
      <span className="inline-flex items-center gap-1">{children}
        {k && <ArrowDownUp className={`h-3 w-3 ${sort.key === k ? "text-ion-400" : "opacity-30"}`} />}</span>
    </th>
  );

  return (
    <>
      <PageHeader
        eyebrow={`Fleet radar · ${subset}`}
        title={<>How healthy is the fleet <span className="grad-text">right now?</span></>}
        description={<>Remaining-useful-life for every {subset} test engine at its last observed cycle, from the{" "}
          <b className="text-slate-200">{MODEL_LABEL[data.model]}</b> model{data.model === data.champion ? " (champion)" : ""}.
          Risk is calibrated from held-out validation errors.</>}
        actions={
          <div className="flex flex-col items-end gap-1.5">
            <span className="label mb-0">Failure horizon</span>
            <Segmented value={horizon} onChange={setHorizon} options={HORIZONS.map((h) => ({ value: h, label: `${h} cycles` }))} />
          </div>
        }
      />

      <div className="stat-grid">
        <Stat delay={0} label="Engines monitored" value={<Counter value={all.length} />} icon={<Plane className="h-4 w-4" />} tone="info" />
        <Stat delay={60} label="Critical / high risk" value={<Counter value={atRisk} />} tone={atRisk ? "bad" : "good"}
          hint={`P(failure within ${horizon} cycles) ≥ 20%`} icon={<AlertOctagon className="h-4 w-4" />} />
        <Stat delay={120} label={`Expected failures ≤ ${horizon} cyc`} value={<Counter value={expectedFailures} format={(v) => v.toFixed(1)} />} tone="warn"
          hint="Sum of per-engine failure probabilities" icon={<Clock className="h-4 w-4" />} />
        <Stat delay={180} label="Mean predicted RUL" value={<><Counter value={avgRul} /><span className="ml-1 text-sm text-slate-500">cycles</span></>}
          icon={<Cpu className="h-4 w-4" />} tone="good" />
      </div>

      <div className="mt-4 flex flex-wrap items-center gap-2">
        <button className={filter === "all" ? "chip-on" : "chip-off"} onClick={() => setFilter("all")}>All · {all.length}</button>
        {LEVELS.map((l) => (
          <button key={l} onClick={() => setFilter(filter === l ? "all" : l)} className="chip capitalize"
            style={filter === l
              ? { color: RISK_COLORS[l], borderColor: `${RISK_COLORS[l]}80`, background: `${RISK_COLORS[l]}1c`, boxShadow: `0 0 16px -6px ${RISK_COLORS[l]}` }
              : { color: "#94a3b8", borderColor: "rgba(26,42,102,0.1)" }}>
            <span className="h-2 w-2 rounded-full" style={{ background: RISK_COLORS[l] }} /> {l} · {counts[l]}
          </button>
        ))}
        <div className="relative ml-auto">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
          <input className="input w-44 py-1.5 pl-8" placeholder="Find engine #" value={query} onChange={(e) => setQuery(e.target.value)} />
        </div>
        <Segmented size="sm" value={view} onChange={setView}
          options={[{ value: "grid", label: <><LayoutGrid className="h-3.5 w-3.5" /> Radar</> }, { value: "table", label: <><Table2 className="h-3.5 w-3.5" /> Table</> }]} />
      </div>

      {view === "grid" ? (
        <div className="mt-4 grid gap-4 xl:grid-cols-[1fr_340px]">
          <Card delay={80} title="Engine radar"
            subtitle={`Ring = predicted remaining life · colour & % = probability of failing within ${horizon} cycles · sorted by risk`}>
            {engines.length === 0 ? <div className="py-12 text-center text-sm text-slate-500">No engines match.</div> : (
              <div className="grid grid-cols-[repeat(auto-fill,minmax(54px,1fr))] gap-1.5">
                {engines.map((e) => (
                  <EngineTile key={e.unit} e={e} p={pAt(e)} level={levelFor(pAt(e))} cap={cap}
                    active={hoveredEngine?.unit === e.unit} onHover={() => setHovered(e.unit)} onOpen={() => open(e.unit)} />
                ))}
              </div>
            )}
          </Card>
          <Card delay={140} className="xl:sticky xl:top-20 xl:self-start" title="Inspector">
            <Inspector e={hoveredEngine} horizon={horizon} onOpen={open} />
          </Card>
        </div>
      ) : (
        <Card className="mt-4" title="Engine risk register" subtitle="Click a column header to sort · click a row to open the engine">
          <div className="max-h-[560px] overflow-auto">
            <table className="w-full">
              <thead className="sticky top-0 z-10 bg-ink-900/95 backdrop-blur">
                <tr className="border-b border-line/[0.06]">
                  <Th k="unit">Unit</Th><Th k="risk">Risk</Th><Th k="last_cycle">Cycles run</Th>
                  <Th k="predicted_rul">Predicted RUL</Th><Th>90% interval</Th>
                  <Th k="safe">Safe cycles</Th><Th k="risk">P(fail ≤ {horizon})</Th>
                  <Th>LightGBM</Th><Th>LSTM</Th><Th k="true_rul">Actual RUL*</Th>
                </tr>
              </thead>
              <tbody>
                {engines.map((e) => {
                  const p = pAt(e);
                  return (
                    <tr key={e.unit} onClick={() => open(e.unit)} className="row-hover">
                      <td className="td font-mono text-slate-300">#{e.unit}</td>
                      <td className="td"><RiskBadge level={levelFor(p)} /></td>
                      <td className="td tabular-nums">{e.last_cycle}</td>
                      <td className="td font-semibold tabular-nums text-slate-100">{fmtNum(e.predicted_rul)}</td>
                      <td className="td tabular-nums text-slate-400">{fmtNum(e.risk.rul_p05, 0)} – {fmtNum(e.risk.rul_p95, 0)}</td>
                      <td className="td tabular-nums">{fmtNum(e.risk.safe_operating_cycles, 0)}</td>
                      <td className="td">
                        <div className="flex items-center gap-2">
                          <div className="h-1.5 w-16 overflow-hidden rounded-full bg-ink-800">
                            <div className="h-full rounded-full" style={{ width: `${p * 100}%`, background: RISK_COLORS[levelFor(p)] }} />
                          </div>
                          <span className="font-mono text-xs tabular-nums">{fmtPct(p)}</span>
                        </div>
                      </td>
                      <td className="td tabular-nums text-slate-400">{fmtNum(e.predictions.lightgbm)}</td>
                      <td className="td tabular-nums text-slate-400">{fmtNum(e.predictions.lstm)}</td>
                      <td className="td tabular-nums text-slate-400">{fmtNum(e.true_rul, 0)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <Explain>
            <b>Safe cycles</b> = cycles the engine can keep running while its probability of failure stays ≤ 5% (5th
            percentile of the predicted life distribution). *Actual RUL comes from NASA's ground-truth file and is shown
            for evaluation only; it is never used as a model input.
          </Explain>
        </Card>
      )}

      <div className="mt-4 grid gap-4 xl:grid-cols-3">
        <Card delay={200} title="Risk mix" subtitle="Click a slice to filter the fleet">
          <div className="relative">
            <ResponsiveContainer width="100%" height={230}>
              <PieChart>
                <Pie data={LEVELS.map((l) => ({ level: l, count: counts[l] }))} dataKey="count" nameKey="level"
                  innerRadius={62} outerRadius={92} paddingAngle={3} stroke="none" cursor="pointer"
                  onClick={(d) => { const l = (d as unknown as { level: RiskLevel }).level; setFilter(filter === l ? "all" : l); }}>
                  {LEVELS.map((l) => (
                    <Cell key={l} fill={RISK_COLORS[l]} fillOpacity={filter === "all" || filter === l ? 0.95 : 0.25} />
                  ))}
                </Pie>
                <Tooltip {...tooltipStyle} />
              </PieChart>
            </ResponsiveContainer>
            <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
              <div className="font-display text-3xl font-semibold text-slate-50">{filter === "all" ? all.length : counts[filter]}</div>
              <div className="text-[11px] capitalize text-slate-500">{filter === "all" ? "engines" : filter}</div>
            </div>
          </div>
          <Explain>
            Critical ≥ 50%, high ≥ 20%, medium ≥ 5% probability of failing within the selected horizon
            ({horizon} cycles). The backend's stored risk level uses the 30-cycle horizon.
          </Explain>
        </Card>

        <Card delay={260} className="xl:col-span-2" title="Predicted vs actual RUL"
          subtitle="Dashed line = perfect prediction · above it = late (optimistic) · click a point to open that engine">
          <ResponsiveContainer width="100%" height={262}>
            <ScatterChart margin={{ right: 10 }}>
              <CartesianGrid {...gridProps} />
              <XAxis type="number" dataKey="true" name="Actual RUL" {...axisProps}
                label={{ value: "actual RUL", position: "insideBottom", offset: -2, fill: THEME.muted, fontSize: 11 }} />
              <YAxis type="number" dataKey="pred" name="Predicted RUL" {...axisProps} width={40} />
              <ZAxis range={[40, 40]} />
              <Tooltip {...tooltipStyle} formatter={(v: number) => fmtNum(v, 1)} />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 150, y: 150 }]} stroke={THEME.plasma} strokeOpacity={0.6} strokeDasharray="4 4" />
              <Scatter data={scatter} onClick={(d: { unit: number }) => open(d.unit)} cursor="pointer">
                {scatter.map((d) => (
                  <Cell key={d.unit} fill={RISK_COLORS[d.level]}
                    fillOpacity={filter === "all" || filter === d.level ? 0.9 : 0.12}
                    stroke={d.unit === hoveredEngine?.unit ? "#1b2652" : "none"} strokeWidth={2} />
                ))}
              </Scatter>
            </ScatterChart>
          </ResponsiveContainer>
        </Card>
      </div>
    </>
  );
}
