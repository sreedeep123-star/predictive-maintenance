import { ArrowLeft, ChevronLeft, ChevronRight, Crosshair } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  Area, AreaChart, CartesianGrid, Line, LineChart, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { api } from "../api";
import { ContributionBars, Heatmap } from "../components/charts";
import {
  axisProps, Card, Counter, ErrorState, Explain, gridProps, Loading, PageHeader, RadialGauge, RiskBadge, Segmented, Slider, Stat, tooltipStyle,
} from "../components/ui";
import { fmtNum, fmtPct, MODEL_COLORS, MODEL_LABEL, RISK_COLORS, SERIES_COLORS, THEME } from "../lib/format";
import { useAsync } from "../lib/useAsync";
import { useAppState } from "../state";

export default function EnginePage() {
  const { unit } = useParams();
  const unitNo = Number(unit);
  const navigate = useNavigate();
  const { subset, model, datasets } = useAppState();
  const { data, error, loading } = useAsync(() => api.unit(subset, unitNo, model), [subset, unitNo, model]);
  const [selected, setSelected] = useState<string[] | null>(null);
  const [normalized, setNormalized] = useState(true);
  const [horizon, setHorizon] = useState(30);
  const [explainer, setExplainer] = useState<"shap" | "ig">("shap");
  const nEngines = datasets.find((d) => d.subset === subset)?.facts.test_units ?? 0;
  const go = (u: number) => nEngines && navigate(`/engine/${((u - 1 + nEngines) % nEngines) + 1}`);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.tagName === "INPUT") return;
      if (e.key === "ArrowRight") go(unitNo + 1);
      if (e.key === "ArrowLeft") go(unitNo - 1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  if (loading) return <Loading label={`Diagnosing engine #${unit}`} />;
  if (error || !data) return <ErrorState error={error ?? new Error("No data")} />;

  const sensors = Object.keys(data.sensors.raw);
  const shown = selected ?? data.explanations.lightgbm_shap.by_sensor.slice(0, 4).map((c) => c.feature).filter((s) => sensors.includes(s));
  const toggleSensor = (s: string) => sensors.includes(s) && setSelected(shown.includes(s) ? shown.filter((x) => x !== s) : [...shown, s]);
  const series = normalized ? data.sensors.normalized : data.sensors.raw;
  const trend = data.sensors.cycle.map((c, i) => ({ cycle: c, ...Object.fromEntries(shown.map((s) => [s, series[s][i]])) }));
  const cdf = data.failure_cdf.cycles.map((c, i) => ({ cycle: c, prob: data.failure_cdf.prob[i] }));
  const maxH = cdf[cdf.length - 1]?.cycle ?? 150;
  const at = cdf.reduce((best, p) => (Math.abs(p.cycle - horizon) < Math.abs(best.cycle - horizon) ? p : best), cdf[0]);
  const ig = data.explanations.lstm_integrated_gradients;
  const shap = data.explanations.lightgbm_shap;
  const seqLen = ig.time_attribution.length;
  const timeAttr = ig.time_attribution.map((v, i) => ({ step: data.last_cycle - seqLen + 1 + i, v }));
  const topIg = ig.by_sensor.slice(0, 8).map((c) => c.feature);
  // Negated so that life-reducing attributions render red on the diverging scale.
  const heatValues = topIg.map((s) => ig.heatmap.values[ig.heatmap.sensors.indexOf(s)].map((v) => -v));
  const fp = data.risk.failure_prob;
  const color = RISK_COLORS[data.risk_level];
  const pColor = at.prob >= 0.5 ? THEME.alarm : at.prob >= 0.2 ? THEME.flare : at.prob >= 0.05 ? THEME.solar : THEME.ion;

  return (
    <>
      <div className="mb-3 flex items-center justify-between">
        <Link to="/" className="inline-flex items-center gap-1 text-xs text-slate-400 hover:text-ion-300">
          <ArrowLeft className="h-3.5 w-3.5" /> Fleet radar
        </Link>
        <div className="flex items-center gap-2 text-xs text-slate-500">
          <button className="btn-ghost px-2 py-1" onClick={() => go(unitNo - 1)} title="Previous engine (←)"><ChevronLeft className="h-4 w-4" /></button>
          <span className="font-mono">{unitNo} / {nEngines}</span>
          <button className="btn-ghost px-2 py-1" onClick={() => go(unitNo + 1)} title="Next engine (→)"><ChevronRight className="h-4 w-4" /></button>
          <span className="hidden sm:inline">use <span className="kbd">←</span> <span className="kbd">→</span></span>
        </div>
      </div>
      <PageHeader
        eyebrow={`Engine diagnosis · ${subset}`}
        title={<>Engine <span style={{ color }}>#{data.unit}</span></>}
        description={`Observed for ${data.last_cycle} cycles. Prediction by ${MODEL_LABEL[data.model]}; explanations from both models.`}
        actions={<RiskBadge level={data.risk_level} />}
      />

      <Card className="mb-4" delay={40}>
        <div className="grid items-center gap-6 lg:grid-cols-[220px_1fr_260px]">
          <div className="flex justify-center">
            <RadialGauge value={data.predicted_rul} max={150} lo={data.risk.rul_p05} hi={data.risk.rul_p95} color={color} size={210}
              label={<div className="font-display text-5xl font-semibold text-slate-50"><Counter value={data.predicted_rul} /></div>}
              sub={<>cycles remaining<br /><span className="font-mono">90%: {fmtNum(data.risk.rul_p05, 0)}–{fmtNum(data.risk.rul_p95, 0)}</span></>} />
          </div>
          <div>
            <div className="mb-1 flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Crosshair className="h-4 w-4 text-ion-400" /> What-if: how likely is failure within…
            </div>
            <ResponsiveContainer width="100%" height={190}>
              <AreaChart data={cdf} margin={{ top: 10, right: 10 }}
                onClick={(s) => { const l = (s as { activeLabel?: number } | null)?.activeLabel; if (l != null) setHorizon(Number(l)); }}>
                <defs>
                  <linearGradient id="cdf" x1="0" y1="0" x2="1" y2="0">
                    <stop offset="0%" stopColor={THEME.ion} stopOpacity={0.35} />
                    <stop offset="60%" stopColor={THEME.flare} stopOpacity={0.35} />
                    <stop offset="100%" stopColor={THEME.alarm} stopOpacity={0.45} />
                  </linearGradient>
                </defs>
                <CartesianGrid {...gridProps} />
                <XAxis dataKey="cycle" {...axisProps} />
                <YAxis {...axisProps} width={40} domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
                <Tooltip {...tooltipStyle} formatter={(v: number) => [fmtPct(v), "P(failure)"]} labelFormatter={(l) => `within ${l} cycles`} />
                <ReferenceLine y={0.05} stroke={THEME.solar} strokeDasharray="4 4" label={{ value: "5%", fill: THEME.solar, fontSize: 10, position: "right" }} />
                {data.true_rul != null && data.true_rul <= maxH && (
                  <ReferenceLine x={cdf.reduce((b, p) => (Math.abs(p.cycle - data.true_rul!) < Math.abs(b.cycle - data.true_rul!) ? p : b), cdf[0]).cycle}
                    stroke="#94a3b8" strokeDasharray="2 4" label={{ value: "actual failure", fill: "#94a3b8", fontSize: 10, position: "top" }} />
                )}
                <ReferenceLine x={at.cycle} stroke={pColor} strokeWidth={1.5} />
                <ReferenceDot x={at.cycle} y={at.prob} r={6} fill={pColor} stroke="#fff" strokeWidth={2} />
                <Area dataKey="prob" stroke={THEME.flare} fill="url(#cdf)" strokeWidth={2} isAnimationActive={false} />
              </AreaChart>
            </ResponsiveContainer>
            <Slider label="Horizon (drag or click the chart)" value={horizon} min={cdf[0]?.cycle ?? 0} max={maxH} step={1}
              onChange={setHorizon} format={(v) => `${v} cycles`} />
          </div>
          <div className="rounded-2xl border border-line/[0.06] bg-ink-950/50 p-4 text-center">
            <div className="label">P(fail within {at.cycle} cycles)</div>
            <div className="font-display text-6xl font-semibold tabular-nums transition-colors" style={{ color: pColor, textShadow: `0 0 30px ${pColor}66` }}>
              {fmtPct(at.prob, 0)}
            </div>
            <div className="mt-3 grid grid-cols-2 gap-2 text-left text-xs">
              <div className="rounded-lg bg-line/[0.03] p-2"><div className="text-slate-500">Safe cycles</div>
                <div className="font-mono text-base text-solar-400">{fmtNum(data.risk.safe_operating_cycles, 0)}</div></div>
              <div className="rounded-lg bg-line/[0.03] p-2"><div className="text-slate-500">Actual RUL*</div>
                <div className="font-mono text-base text-slate-200">{fmtNum(data.true_rul, 0)}</div></div>
            </div>
            <div className="mt-2 text-[10.5px] text-slate-600">*ground truth, evaluation only</div>
          </div>
        </div>
        <Explain>
          The failure curve combines the model's prediction with the empirical distribution of its errors on held-out
          validation engines with similar predicted RUL, so the uncertainty reflects how this model actually performs.
          Drag the slider to read off the risk for any maintenance window.
        </Explain>
      </Card>

      <div className="stat-grid">
        <Stat delay={80} label="LightGBM says" value={`${fmtNum(data.predictions.lightgbm, 0)} cyc`} tone="info" />
        <Stat delay={120} label="LSTM says" value={`${fmtNum(data.predictions.lstm, 0)} cyc`} tone="good" />
        <Stat delay={160} label="P(fail ≤ 10)" value={fmtPct(fp["10"])} tone={fp["10"] >= 0.2 ? "bad" : "default"} />
        <Stat delay={200} label="P(fail ≤ 50)" value={fmtPct(fp["50"])} tone={fp["50"] >= 0.5 ? "bad" : fp["50"] >= 0.2 ? "warn" : "default"} />
      </div>

      <div className="mt-4 grid gap-4 xl:grid-cols-2">
        <Card delay={120} title="Why this RUL?"
          subtitle={explainer === "shap"
            ? `LightGBM · TreeSHAP — base ${fmtNum(shap.base_value)} + contributions = ${fmtNum(shap.prediction)} cycles`
            : `LSTM · Integrated Gradients — baseline ${fmtNum(ig.baseline_prediction)} → ${fmtNum(ig.prediction)} cycles (gap ${fmtNum(ig.completeness_gap, 2)})`}
          actions={<Segmented size="sm" value={explainer} onChange={setExplainer}
            options={[{ value: "shap", label: "SHAP", dot: MODEL_COLORS.lightgbm }, { value: "ig", label: "Int. Gradients", dot: MODEL_COLORS.lstm }]} />}>
          <ContributionBars items={explainer === "shap" ? shap.by_sensor : ig.by_sensor} onSelect={toggleSensor} selected={shown} />
          <Explain>
            Each bar is a sensor's contribution to the predicted life (SHAP sums the sensor's engineered features).
            <span className="text-alarm-300"> Red</span> bars pull the predicted life down (the sensor shows degradation);
            <span className="text-ion-300"> teal</span> bars push it up. <b>Click a bar</b> to add or remove that sensor in the history chart.
          </Explain>
        </Card>

        <Card delay={160} title="Sensor history" subtitle="Defaults to the sensors that drive this prediction most"
          actions={<Segmented size="sm" value={normalized ? "n" : "r"} onChange={(v) => setNormalized(v === "n")}
            options={[{ value: "n", label: "normalised" }, { value: "r", label: "raw" }]} />}>
          <div className="mb-3 flex flex-wrap gap-1.5">
            {sensors.map((s) => {
              const i = shown.indexOf(s);
              const c = i >= 0 ? SERIES_COLORS[i % SERIES_COLORS.length] : undefined;
              return (
                <button key={s} title={data.sensors.descriptions[s]} onClick={() => toggleSensor(s)}
                  className="rounded-full border px-2.5 py-0.5 font-mono text-[11px] transition-all"
                  style={c ? { color: c, borderColor: `${c}70`, background: `${c}18` } : { color: "#64748b", borderColor: "rgba(26,42,102,0.08)" }}>
                  {s}
                </button>
              );
            })}
          </div>
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={trend}>
              <CartesianGrid {...gridProps} />
              <XAxis dataKey="cycle" {...axisProps} />
              <YAxis {...axisProps} width={50} domain={["auto", "auto"]} tickFormatter={(v) => fmtNum(v, normalized ? 1 : 0)} />
              <Tooltip {...tooltipStyle} formatter={(v: number, n: string) => [fmtNum(v, 3), `${n} · ${data.sensors.descriptions[n]}`]} />
              {shown.map((s, i) => (
                <Line key={s} dataKey={s} dot={false} stroke={SERIES_COLORS[i % SERIES_COLORS.length]} strokeWidth={1.8} isAnimationActive={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </Card>
      </div>

      <Card className="mt-4" delay={200} title="When did each sensor matter?"
        subtitle={`LSTM attribution over the last ${seqLen} cycles · top 8 sensors · red = reduces predicted RUL, teal = increases it`}>
        <div className="grid gap-4 xl:grid-cols-3">
          <div className="xl:col-span-2">
            <Heatmap rows={topIg} cols={timeAttr.map((t) => t.step)} values={heatValues} cellH={17}
              format={(v) => `${fmtNum(-v, 3)} cycles`} />
          </div>
          <ResponsiveContainer width="100%" height={220}>
            <AreaChart data={timeAttr}>
              <defs>
                <linearGradient id="ta" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor={THEME.plasma} stopOpacity={0.5} />
                  <stop offset="100%" stopColor={THEME.plasma} stopOpacity={0.02} />
                </linearGradient>
              </defs>
              <CartesianGrid {...gridProps} />
              <XAxis dataKey="step" {...axisProps} />
              <YAxis {...axisProps} width={40} />
              <Tooltip {...tooltipStyle} formatter={(v: number) => [fmtNum(v, 2), "attribution"]} />
              <ReferenceLine y={0} stroke="#475569" />
              <Area dataKey="v" name="attribution" stroke={THEME.plasma} fill="url(#ta)" strokeWidth={2} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
        <Explain>
          Attributions add up (within the completeness gap) to the difference between this prediction and the
          prediction for an all-average sensor window. Strong colour in the most recent cycles means the latest readings
          drove the estimate.
        </Explain>
      </Card>
    </>
  );
}
