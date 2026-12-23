import { Trophy } from "lucide-react";
import { useState } from "react";
import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis,
} from "recharts";
import { api, type Metrics, type ModelName } from "../api";
import { axisProps, Card, ErrorState, Explain, gridProps, Loading, PageHeader, Segmented, Stat, tooltipStyle } from "../components/ui";
import { fmtInt, fmtNum, fmtPct, MODEL_COLORS, MODEL_LABEL, THEME } from "../lib/format";
import { useAsync } from "../lib/useAsync";
import { useAppState } from "../state";

const MODELS: ModelName[] = ["lightgbm", "lstm"];
const COLORS = MODEL_COLORS as Record<ModelName, string>;
type Split = "validation" | "test" | "test_capped_truth";

function metricRow({ label, get, better, digits = 2 }: {
  label: string;
  get: (m: Metrics) => number;
  better: "low" | "high";
  digits?: number;
}) {
  return { label, get, better, digits };
}

const ROWS = [
  metricRow({ label: "RMSE", get: (m) => m.rmse, better: "low" }),
  metricRow({ label: "MAE", get: (m) => m.mae, better: "low" }),
  metricRow({ label: "R²", get: (m) => m.r2, better: "high", digits: 3 }),
  metricRow({ label: "NASA score (sum)", get: (m) => m.nasa_score, better: "low", digits: 1 }),
  metricRow({ label: "NASA score / engine", get: (m) => m.nasa_score_mean, better: "low", digits: 2 }),
  metricRow({ label: "Mean error (bias)", get: (m) => m.mean_error, better: "low", digits: 2 }),
  metricRow({ label: "Late predictions", get: (m) => m.late_fraction, better: "low" }),
];

export default function ModelsPage() {
  const { subset } = useAppState();
  const rep = useAsync(() => api.models(subset), [subset]);
  const shap = useAsync(() => api.globalShap(subset), [subset]);
  const [scatterModel, setScatterModel] = useState<ModelName | "both">("both");
  const [heroSplit, setHeroSplit] = useState<Split>("test");

  if (rep.loading) return <Loading label="Loading model report" />;
  if (rep.error || !rep.data) return <ErrorState error={rep.error ?? new Error("No data")} />;
  const r = rep.data;
  const m = r.metrics;

  const splits = [
    { key: "validation" as const, label: `Validation (${m.validation.n_engines} held-out engines, all windows)` },
    { key: "test" as const, label: `Test (${m.test.n_engines} engines, last cycle, raw truth)` },
    { key: "test_capped_truth" as const, label: "Test vs capped truth" },
  ];

  const lstmCurve = r.lstm.history.val_rmse.map((v, i) => ({
    epoch: i + 1, val_rmse: v, train_loss: r.lstm.history.train_loss[i], val_loss: r.lstm.history.val_loss[i],
  }));
  const lgbmCurve = r.lightgbm.history.val_rmse.map((v, i) => ({
    iter: i * 10, val_rmse: v, train_rmse: r.lightgbm.history.train_rmse[i],
  }));
  const vs = r.validation_samples;
  const scatter = (k: ModelName) => vs.true.map((t, i) => ({ true: t, pred: vs[k][i] }));
  const errBuckets = [-60, -40, -20, -10, 0, 10, 20, 40, 60];
  const errHist = errBuckets.slice(0, -1).map((lo, i) => {
    const hi = errBuckets[i + 1];
    const row: Record<string, number | string> = { bucket: `${lo}…${hi}` };
    for (const k of MODELS) {
      row[k] = r.test_predictions.filter((p) => {
        const d = p[k] - p.true_rul;
        return d >= lo && d < hi;
      }).length;
    }
    return row;
  });

  return (
    <>
      <PageHeader
        eyebrow={`Model lab · ${subset}`}
        title={<><span style={{ color: COLORS.lightgbm }}>LightGBM</span> <span className="text-slate-600">vs</span> <span style={{ color: COLORS.lstm }}>LSTM</span></>}
        description={`Gradient-boosted trees on engineered rolling/trend/lag features vs a PyTorch LSTM on raw ${r.config.preprocess.sequence_length as number}-cycle sensor windows. Trained ${new Date(r.trained_at).toLocaleString()}.`}
        actions={<Segmented value={heroSplit} onChange={setHeroSplit}
          options={[{ value: "validation", label: "Validation" }, { value: "test", label: "Test" }, { value: "test_capped_truth", label: "Test · capped" }]} />}
      />

      <div className="mb-4 stat-grid">
        {MODELS.flatMap((k, j) => [
          <Stat key={`${k}-rmse`} delay={j * 120} label={`${MODEL_LABEL[k]} RMSE`} tone={k === "lstm" ? "brand" : "info"}
            value={<>{fmtNum(m[heroSplit][k].rmse, 2)}<span className="ml-1 text-sm text-slate-500">cycles</span></>}
            hint={`MAE ${fmtNum(m[heroSplit][k].mae, 2)} · R² ${fmtNum(m[heroSplit][k].r2, 3)}`} />,
          <Stat key={`${k}-nasa`} delay={j * 120 + 60} label={`${MODEL_LABEL[k]} NASA score`} tone={k === "lstm" ? "brand" : "info"}
            value={fmtNum(m[heroSplit][k].nasa_score, 0)} hint={`${fmtPct(m[heroSplit][k].late_fraction)} late predictions`} />,
        ])}
      </div>

      <Card title={<span className="flex items-center gap-2"><Trophy className="h-4 w-4 text-solar-400" /> Champion: <span style={{ color: COLORS[m.champion] }}>{MODEL_LABEL[m.champion]}</span></span>}
        subtitle={`Selection rule: ${m.champion_rule}`}>
        <div className="overflow-x-auto">
          <table className="w-full">
            <thead>
              <tr className="border-b border-line/[0.06]">
                <th className="th">Metric</th>
                {splits.map((s) => <th key={s.key} className={`th cursor-pointer ${s.key === heroSplit ? "text-ion-300" : ""}`} colSpan={2}
                  onClick={() => setHeroSplit(s.key)}>{s.label}</th>)}
              </tr>
              <tr className="border-b border-line/[0.06]">
                <th />
                {splits.map((s) => MODELS.map((k) => <th key={s.key + k} className="th" style={{ color: COLORS[k] }}>{MODEL_LABEL[k]}</th>))}
              </tr>
            </thead>
            <tbody>
              {ROWS.map((row) => (
                <tr key={row.label} className="border-b border-line/[0.04] transition-colors hover:bg-line/[0.02]">
                  <td className="td text-slate-400">{row.label}</td>
                  {splits.map((s) => {
                    const vals = MODELS.map((k) => row.get(m[s.key][k]));
                    const best = row.label.startsWith("Mean error")
                      ? vals.indexOf(vals.reduce((a, b) => (Math.abs(b) < Math.abs(a) ? b : a)))
                      : vals.indexOf(row.better === "low" ? Math.min(...vals) : Math.max(...vals));
                    return MODELS.map((k, i) => (
                      <td key={s.key + k} className={`td tabular-nums ${i === best ? "font-semibold text-ion-300" : ""} ${s.key === heroSplit ? "bg-ion-400/[0.03]" : ""}`}>
                        {row.label === "Late predictions" ? fmtPct(vals[i]) : fmtNum(vals[i], row.digits)}
                      </td>
                    ));
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Explain>
          <b>NASA asymmetric score</b>: with d = predicted − actual RUL, s(d) = e<sup>−d/13</sup> − 1 if d &lt; 0 and
          e<sup>d/10</sup> − 1 if d ≥ 0, summed over engines (lower is better). Overestimating RUL is penalised more
          heavily than underestimating it: a late prediction means maintenance is planned after the engine has
          already failed (unplanned downtime, safety risk, secondary damage), while an early one only wastes some
          useful life. A 20-cycle late error costs e<sup>2</sup> − 1 ≈ 6.4, a 20-cycle early error only ≈ 3.7.
          <br />
          <b>Raw vs capped truth</b>: models are trained on RUL capped at {String(r.config.preprocess.rul_cap)} cycles, because early-life
          degradation is not observable. Test engines whose true RUL exceeds the cap inflate raw-truth errors even when
          the model correctly reports "healthy, ≥ cap".
        </Explain>
      </Card>

      <Card className="mt-4" title="Predicted vs actual RUL · validation sample"
        subtitle={`${fmtInt(vs.true.length)} windows from held-out engines · toggle models to compare their error clouds`}
        actions={<Segmented size="sm" value={scatterModel} onChange={setScatterModel}
          options={[{ value: "both", label: "Overlay" }, { value: "lightgbm", label: "LightGBM", dot: COLORS.lightgbm }, { value: "lstm", label: "LSTM", dot: COLORS.lstm }]} />}>
        <ResponsiveContainer width="100%" height={320}>
          <ScatterChart>
            <CartesianGrid {...gridProps} />
            <XAxis type="number" dataKey="true" {...axisProps} name="actual" domain={[0, 130]} />
            <YAxis type="number" dataKey="pred" {...axisProps} width={40} name="predicted" domain={[0, 150]} />
            <ZAxis range={[12, 12]} />
            <Tooltip {...tooltipStyle} formatter={(v: number) => fmtNum(v, 1)} />
            <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 125, y: 125 }]} stroke="#1b2652" strokeOpacity={0.45} strokeDasharray="4 4" />
            {MODELS.filter((k) => scatterModel === "both" || scatterModel === k).map((k) => (
              <Scatter key={k} name={MODEL_LABEL[k]} data={scatter(k)} fill={COLORS[k]} fillOpacity={scatterModel === "both" ? 0.3 : 0.5} isAnimationActive={false} />
            ))}
          </ScatterChart>
        </ResponsiveContainer>
      </Card>

      <div className="mt-4 grid gap-4 xl:grid-cols-3">
        <Card title="LSTM learning curve" subtitle={`Best epoch ${r.lstm.best_epoch} of ${r.lstm.epochs_run} · early stopping · trained on ${r.lstm.device}`}>
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={lstmCurve}>
              <CartesianGrid {...gridProps} />
              <XAxis dataKey="epoch" {...axisProps} />
              <YAxis {...axisProps} width={40} />
              <Tooltip {...tooltipStyle} formatter={(v: number) => fmtNum(v, 3)} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <ReferenceLine x={r.lstm.best_epoch} stroke={THEME.solar} strokeDasharray="4 4"
                label={{ value: "best", fill: THEME.solar, fontSize: 10, position: "top" }} />
              <Line dataKey="val_rmse" name="val RMSE (cycles)" stroke={COLORS.lstm} strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </Card>
        <Card title="LightGBM learning curve" subtitle={`Best iteration ${r.lightgbm.best_iteration} · ${r.lightgbm.n_features} features`}>
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={lgbmCurve}>
              <CartesianGrid {...gridProps} />
              <XAxis dataKey="iter" {...axisProps} />
              <YAxis {...axisProps} width={40} />
              <Tooltip {...tooltipStyle} formatter={(v: number) => fmtNum(v, 2)} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Line dataKey="train_rmse" name="train RMSE" stroke={THEME.muted} dot={false} />
              <Line dataKey="val_rmse" name="val RMSE" stroke={COLORS.lightgbm} strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </Card>
        <Card title="Test error distribution" subtitle="Engines by prediction error d = predicted − actual">
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={errHist}>
              <CartesianGrid {...gridProps} vertical={false} />
              <XAxis dataKey="bucket" {...axisProps} interval={0} angle={-30} textAnchor="end" height={45} />
              <YAxis {...axisProps} width={30} allowDecimals={false} />
              <Tooltip {...tooltipStyle} />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              {MODELS.map((k) => <Bar key={k} dataKey={k} name={MODEL_LABEL[k]} fill={COLORS[k]} />)}
            </BarChart>
          </ResponsiveContainer>
        </Card>
      </div>

      <div className="mt-4 grid gap-4 xl:grid-cols-2">
        <Card title="Global sensor importance · TreeSHAP (LightGBM)"
          subtitle={shap.data ? `Mean |SHAP| over ${fmtInt(shap.data.n_samples)} validation rows, grouped by physical sensor` : ""}>
          {shap.loading ? <Loading /> : shap.error || !shap.data ? <ErrorState error={shap.error ?? new Error("No data")} /> : (
            <>
              <ResponsiveContainer width="100%" height={340}>
                <BarChart data={shap.data.by_sensor.slice(0, 15)} layout="vertical" margin={{ left: 10 }}>
                  <CartesianGrid {...gridProps} horizontal={false} />
                  <XAxis type="number" {...axisProps} />
                  <YAxis type="category" dataKey="feature" {...axisProps} width={72} />
                  <Tooltip {...tooltipStyle} formatter={(v: number) => [`${fmtNum(v, 2)} cycles`, "mean |SHAP|"]}
                    labelFormatter={(l, p) => `${l} · ${p?.[0]?.payload?.description ?? ""}`} />
                  <Bar dataKey="importance" radius={4}>
                    {shap.data.by_sensor.slice(0, 15).map((s, i) => (
                      <Cell key={s.feature} fill={COLORS.lightgbm} fillOpacity={1 - i * 0.05} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
              <Explain>
                Average absolute change in predicted RUL (cycles) attributable to each sensor. Top sensors are the
                strongest degradation indicators fleet-wide; the engine detail page shows the per-engine breakdown.
              </Explain>
            </>
          )}
        </Card>

        <Card title="Calibrated uncertainty · validation residuals by predicted RUL"
          subtitle="Used to convert point predictions into failure probabilities for scheduling">
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-line/[0.06]">
                  <th className="th">Model</th><th className="th">Predicted RUL bin</th><th className="th">n</th>
                  <th className="th">Bias</th><th className="th">Std</th><th className="th">5–95% error</th>
                </tr>
              </thead>
              <tbody>
                {MODELS.flatMap((k) => r.residuals[k].map((b) => (
                  <tr key={k + b.bin} className="border-b border-line/[0.04]">
                    <td className="td" style={{ color: COLORS[k] }}>{MODEL_LABEL[k]}</td>
                    <td className="td tabular-nums">{b.pred_low == null ? "≤" : fmtNum(b.pred_low, 0)} – {b.pred_high == null ? "∞" : fmtNum(b.pred_high, 0)}</td>
                    <td className="td tabular-nums">{fmtInt(b.n)}</td>
                    <td className="td tabular-nums">{fmtNum(b.mean_residual, 1)}</td>
                    <td className="td tabular-nums">{fmtNum(b.std_residual, 1)}</td>
                    <td className="td tabular-nums">{fmtNum(b.p05, 0)} … {fmtNum(b.p95, 0)}</td>
                  </tr>
                )))}
              </tbody>
            </table>
          </div>
          <Explain>
            Error = actual − predicted on held-out engines. Errors grow with predicted RUL: degradation is
            easier to read near end of life, so a healthy-looking engine's remaining life is more uncertain.
          </Explain>
        </Card>
      </div>

      <Card className="mt-4" title="Pipeline configuration & data handling">
        <div className="grid gap-4 text-xs md:grid-cols-3">
          <div>
            <div className="label">Features ({r.preprocessor.feature_cols.length})</div>
            <div className="font-mono text-slate-300">{r.preprocessor.feature_cols.join(", ")}</div>
            <div className="label mt-3">Dropped</div>
            {Object.entries(r.preprocessor.dropped_cols).map(([k, v]) => (
              <div key={k} className="text-slate-400"><span className="font-mono text-slate-300">{k}</span>: {v}</div>
            ))}
          </div>
          <div className="space-y-1 text-slate-400">
            <div><span className="text-slate-300">Normalisation:</span> {r.preprocessor.normalisation} ({r.preprocessor.n_regimes} regime{r.preprocessor.n_regimes > 1 ? "s" : ""})</div>
            <div><span className="text-slate-300">Missing values:</span> {r.preprocessor.missing_value_strategy}</div>
            <div><span className="text-slate-300">Engine split:</span> {r.split.train_units} train / {r.split.val_units} validation engines</div>
            <div><span className="text-slate-300">Windows:</span> {fmtInt(r.windows.train)} train · {fmtInt(r.windows.val)} val · {fmtInt(r.windows.test)} test</div>
            <div><span className="text-slate-300">RUL cap:</span> {String(r.config.preprocess.rul_cap)} · seed {String(r.config.preprocess.seed)}</div>
          </div>
          <div className="space-y-1 text-slate-400">
            <div><span className="text-slate-300">LSTM:</span> {String(r.config.lstm.num_layers)} layers × {String(r.config.lstm.hidden_size)} hidden, dropout {String(r.config.lstm.dropout)}, AdamW lr {String(r.config.lstm.learning_rate)}, Huber loss, ReduceLROnPlateau</div>
            <div><span className="text-slate-300">Timings (s):</span> {Object.entries(r.timings_s).map(([k, v]) => `${k} ${v}`).join(" · ")}</div>
          </div>
        </div>
      </Card>
    </>
  );
}
