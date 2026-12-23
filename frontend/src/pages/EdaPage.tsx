import { useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { api } from "../api";
import { Heatmap, Histogram } from "../components/charts";
import { axisProps, Card, Counter, ErrorState, Explain, gridProps, Loading, PageHeader, Segmented, Stat, tooltipStyle } from "../components/ui";
import { fmtInt, fmtNum, fmtPct, SERIES_COLORS, THEME } from "../lib/format";
import { useAsync } from "../lib/useAsync";
import { useAppState } from "../state";

function SensorChips({ sensors, value, onChange, descriptions }: {
  sensors: string[];
  value: string;
  onChange: (s: string) => void;
  descriptions: Record<string, string>;
}) {
  return (
    <div className="flex flex-wrap gap-1">
      {sensors.map((s) => (
        <button key={s} title={descriptions[s]} onClick={() => onChange(s)} className={`${s === value ? "chip-on" : "chip-off"} px-2 py-0.5 font-mono text-[10.5px]`}>
          {s}
        </button>
      ))}
    </div>
  );
}

export default function EdaPage() {
  const { subset } = useAppState();
  const { data: eda, error, loading } = useAsync(() => api.eda(subset), [subset]);
  const [distSensor, setDistSensor] = useState<string | null>(null);
  const [trendSensor, setTrendSensor] = useState<string | null>(null);
  const [hidden, setHidden] = useState<Set<string> | null>(null);
  const [focus, setFocus] = useState<string | null>(null);

  if (loading) return <Loading label="Loading signals" />;
  if (error || !eda) return <ErrorState error={error ?? new Error("No data")} />;

  const sensors = eda.summary.informative_sensors;
  const topCorr = eda.correlation.rul_correlation.slice(0, 6).map((c) => c.feature);
  const ds = distSensor ?? topCorr[0];
  const ts = trendSensor ?? topCorr[0];
  const units = Object.keys(eda.trends);
  const maxLen = Math.max(...units.map((u) => eda.trends[u].cycle.length));
  const trendData = Array.from({ length: maxLen }, (_, i) => ({
    cycle: i + 1,
    ...Object.fromEntries(units.map((u) => [`#${u}`, eda.trends[u][ts]?.[i]])),
  }));
  const ex = eda.explanations;
  const settingsKeys = Object.keys(eda.operating_conditions[0]?.settings ?? {});
  const hiddenSet = hidden ?? new Set(sensors.filter((s) => !topCorr.includes(s)));
  const toggle = (s: string) => {
    const next = new Set(hiddenSet);
    if (next.has(s)) next.delete(s); else next.add(s);
    setHidden(next);
  };
  const degMode = hidden == null ? "top" : hiddenSet.size === 0 ? "all" : hiddenSet.size === sensors.length ? "none" : "custom";

  return (
    <>
      <PageHeader eyebrow={`Signal explorer · ${subset}`}
        title={<>What do the sensors <span className="grad-text">reveal?</span></>}
        description="Generated automatically from the actual C-MAPSS files during training. Each view explains what it means for equipment health." />

      <div className="stat-grid">
        <Stat delay={0} label="Training engines" value={<Counter value={eda.summary.train_units} />} hint={`${fmtInt(eda.summary.train_rows)} rows`} tone="good" />
        <Stat delay={50} label="Test engines" value={<Counter value={eda.summary.test_units} />} hint={`${fmtInt(eda.summary.test_rows)} rows`} tone="info" />
        <Stat delay={100} label="Operating regimes" value={<Counter value={eda.summary.n_regimes} />} />
        <Stat delay={150} label="Informative sensors" value={<><Counter value={sensors.length} /><span className="text-base text-slate-500"> / 21</span></>} />
        <Stat delay={200} label="Median life" value={<><Counter value={eda.lifecycle.stats["50%"]} /><span className="ml-1 text-sm text-slate-500">cyc</span></>}
          hint={`range ${fmtNum(eda.lifecycle.stats.min, 0)}–${fmtNum(eda.lifecycle.stats.max, 0)}`} tone="warn" />
      </div>

      <Card className="mt-4" delay={80} title="Degradation signatures"
        subtitle="Mean normalised value of each sensor vs cycles remaining before failure · click legend items or chips to toggle, hover to spotlight"
        actions={<Segmented size="sm" value={degMode} onChange={(v) => {
          if (v === "top") setHidden(null);
          else if (v === "all") setHidden(new Set());
          else if (v === "none") setHidden(new Set(sensors));
        }} options={[{ value: "top", label: "Top 6" }, { value: "all", label: "All" }, { value: "none", label: "None" },
          ...(degMode === "custom" ? [{ value: "custom" as const, label: "Custom" }] : [])]} />}>
        <div className="mb-3 flex flex-wrap gap-1">
          {sensors.map((s, i) => {
            const c = SERIES_COLORS[i % SERIES_COLORS.length];
            const on = !hiddenSet.has(s);
            return (
              <button key={s} title={eda.sensor_descriptions[s]} onClick={() => toggle(s)}
                onMouseEnter={() => on && setFocus(s)} onMouseLeave={() => setFocus(null)}
                className="rounded-full border px-2.5 py-0.5 font-mono text-[11px] transition-all"
                style={on ? { color: c, borderColor: `${c}70`, background: `${c}18` } : { color: "#97a1be", borderColor: "rgba(26,42,102,0.06)" }}>
                {s}
              </button>
            );
          })}
        </div>
        <ResponsiveContainer width="100%" height={330}>
          <LineChart data={eda.degradation}>
            <CartesianGrid {...gridProps} />
            <XAxis dataKey="rul" {...axisProps} label={{ value: "cycles remaining until failure →", position: "insideBottom", offset: -2, fill: THEME.muted, fontSize: 11 }} />
            <YAxis {...axisProps} width={40} />
            <Tooltip {...tooltipStyle} formatter={(v: number) => fmtNum(v, 3)} labelFormatter={(l) => `${l} cycles before failure`} />
            <Legend wrapperStyle={{ fontSize: 11 }} onClick={(e) => toggle(String((e as { dataKey?: unknown }).dataKey))}
              onMouseEnter={(e) => setFocus(String((e as { dataKey?: unknown }).dataKey))} onMouseLeave={() => setFocus(null)} />
            {sensors.map((s, i) => (
              <Line key={s} dataKey={s} dot={false} hide={hiddenSet.has(s)} stroke={SERIES_COLORS[i % SERIES_COLORS.length]}
                strokeWidth={focus === s ? 3 : 1.6} strokeOpacity={focus && focus !== s ? 0.15 : 1} isAnimationActive={false} />
            ))}
          </LineChart>
        </ResponsiveContainer>
        <Explain>{ex.degradation}</Explain>
      </Card>

      <div className="mt-4 grid gap-4 xl:grid-cols-2">
        <Card delay={120} title="Engine lifecycle distribution" subtitle="Total cycles to failure (training engines)">
          <Histogram bins={eda.lifecycle.histogram} color={THEME.ion} xLabel="cycles to failure" />
          <Explain>{ex.lifecycle}</Explain>
        </Card>
        <Card delay={160} title="RUL distributions" subtitle="Training (uncapped) vs test ground truth">
          <div className="grid grid-cols-2 gap-2">
            <div><div className="label">Train</div><Histogram bins={eda.rul.train_histogram} color={THEME.plasma} height={190} /></div>
            <div><div className="label">Test ground truth</div><Histogram bins={eda.rul.test_histogram} color={THEME.flare} height={190} /></div>
          </div>
          <Explain>{ex.rul}</Explain>
        </Card>
      </div>

      <div className="mt-4 grid gap-4 xl:grid-cols-2">
        <Card title="Sensor ↔ RUL correlation heatmap" subtitle="Pearson correlation on normalised training data">
          <Heatmap rows={eda.correlation.labels} cols={eda.correlation.labels} values={eda.correlation.matrix} maxAbs={1} cellH={20} />
          <Explain>{ex.correlation}</Explain>
        </Card>
        <Card title="Correlation with RUL" subtitle="Sorted by strength · click a bar to explore that sensor below">
          <ResponsiveContainer width="100%" height={400}>
            <BarChart data={eda.correlation.rul_correlation} layout="vertical" margin={{ left: 10 }}>
              <CartesianGrid {...gridProps} horizontal={false} />
              <XAxis type="number" domain={[-1, 1]} {...axisProps} />
              <YAxis type="category" dataKey="feature" {...axisProps} width={50} />
              <Tooltip {...tooltipStyle} formatter={(v: number) => fmtNum(v, 3)}
                labelFormatter={(l) => `${l} · ${eda.sensor_descriptions[l as string] ?? ""}`} />
              <Bar dataKey="corr" radius={4} cursor="pointer"
                onClick={(d) => { const f = (d as unknown as { feature: string }).feature; if (sensors.includes(f)) { setTrendSensor(f); setDistSensor(f); } }}>
                {eda.correlation.rul_correlation.map((c) => (
                  <Cell key={c.feature} fill={c.corr < 0 ? THEME.alarm : THEME.ion} fillOpacity={c.feature === ts ? 1 : 0.65} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </Card>
      </div>

      <div className="mt-4 grid gap-4 xl:grid-cols-2">
        <Card title="Sensor trends for sample engines" subtitle={`${ts} · ${eda.sensor_descriptions[ts] ?? ""}`}>
          <SensorChips sensors={sensors} value={ts} onChange={setTrendSensor} descriptions={eda.sensor_descriptions} />
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={trendData} margin={{ top: 12 }}>
              <CartesianGrid {...gridProps} />
              <XAxis dataKey="cycle" {...axisProps} />
              <YAxis {...axisProps} width={55} domain={["auto", "auto"]} />
              <Tooltip {...tooltipStyle} formatter={(v: number) => fmtNum(v, 3)} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              {units.map((u, i) => (
                <Line key={u} dataKey={`#${u}`} dot={false} stroke={SERIES_COLORS[i % SERIES_COLORS.length]} strokeWidth={1.4} isAnimationActive={false} connectNulls={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
          <Explain>{ex.trends}</Explain>
        </Card>
        <Card title="Sensor distribution" subtitle={`${ds} · ${eda.sensor_descriptions[ds] ?? ""}`}>
          <SensorChips sensors={sensors} value={ds} onChange={setDistSensor} descriptions={eda.sensor_descriptions} />
          <div className="mt-3"><Histogram bins={eda.sensor_distributions[ds]} color={THEME.plasma} height={260} /></div>
          <Explain>{ex.sensor_distributions}</Explain>
        </Card>
      </div>

      <div className="mt-4 grid gap-4 xl:grid-cols-2">
        <Card title="Operating conditions" subtitle="Detected regimes and their mean settings / sensor levels">
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-line/[0.06]">
                  <th className="th">Regime</th><th className="th">Rows</th>
                  {settingsKeys.map((k) => <th key={k} className="th">{k}</th>)}
                  {topCorr.slice(0, 4).map((s) => <th key={s} className="th">{s}</th>)}
                </tr>
              </thead>
              <tbody>
                {eda.operating_conditions.map((r) => (
                  <tr key={r.regime} className="border-b border-line/[0.04] hover:bg-line/[0.02]">
                    <td className="td font-mono text-ion-300">{r.regime}</td>
                    <td className="td tabular-nums">{fmtInt(r.rows)}</td>
                    {settingsKeys.map((k) => <td key={k} className="td tabular-nums">{fmtNum(r.settings[k], 3)}</td>)}
                    {topCorr.slice(0, 4).map((s) => <td key={s} className="td tabular-nums">{fmtNum(r.sensor_means[s], 2)}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Explain>{ex.operating_conditions}</Explain>
        </Card>
        <Card title="Outlier analysis" subtitle="Robust z-score > 4 within operating regime">
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={eda.outliers}>
              <CartesianGrid {...gridProps} vertical={false} />
              <XAxis dataKey="feature" {...axisProps} />
              <YAxis {...axisProps} width={40} allowDecimals={false} />
              <Tooltip {...tooltipStyle} formatter={(v: number, n: string) => [fmtInt(v), n]}
                labelFormatter={(l) => {
                  const o = eda.outliers.find((x) => x.feature === l);
                  return `${l} · ${fmtPct(o?.fraction ?? 0, 2)} of rows`;
                }} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Bar dataKey="count" name="outliers" fill={THEME.flare} radius={[4, 4, 0, 0]} />
              <Bar dataKey="within_30_cycles_of_failure" name="…within 30 cycles of failure" fill={THEME.alarm} radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
          <Explain>{ex.outliers}</Explain>
        </Card>
      </div>

      <Card className="mt-4" title="Missing values & data quality" subtitle="From the validation step">
        <div className="grid gap-4 md:grid-cols-3">
          {Object.entries(eda.missing).map(([kind, m]) => {
            const missing = Object.entries(m.missing_by_column);
            return (
              <div key={kind} className="rounded-xl border border-line/[0.06] bg-ink-950/40 p-3 text-xs">
                <div className="label">{kind}</div>
                <div className={missing.length ? "text-solar-300" : "text-mint-300"}>{missing.length ? missing.map(([c, n]) => `${c}: ${n}`).join(", ") : "No missing values"}</div>
                {m.issues.map((i, k) => (
                  <div key={k} className="mt-1 text-slate-400">[{i.severity}] {i.message}</div>
                ))}
              </div>
            );
          })}
        </div>
        <Explain>{ex.missing}</Explain>
      </Card>
    </>
  );
}
