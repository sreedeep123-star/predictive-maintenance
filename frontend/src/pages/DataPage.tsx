import { CheckCircle2, CloudDownload, Cpu, FileWarning, Loader2, ShieldCheck, Upload, XCircle } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api, ApiError, type QualityReport, type TrainingRun } from "../api";
import { Card, ErrorState, Explain, PageHeader } from "../components/ui";
import { fmtInt, fmtNum, MODEL_LABEL } from "../lib/format";
import { useAsync } from "../lib/useAsync";
import { useAppState } from "../state";

function QualityView({ reports }: { reports: Record<string, QualityReport> }) {
  return (
    <div className="grid gap-3 md:grid-cols-3">
      {Object.entries(reports).map(([kind, r]) => (
        <div key={kind} className={`rounded-xl border p-3 text-xs ${r.is_valid ? "border-mint-400/40 bg-mint-400/[0.04]" : "border-alarm-400/40 bg-alarm-400/[0.04]"}`}>
          <div className="mb-2 flex items-center gap-2 text-sm font-medium">
            {r.is_valid ? <CheckCircle2 className="h-4 w-4 text-mint-300" /> : <XCircle className="h-4 w-4 text-alarm-400" />}
            {kind} file
          </div>
          <div className="text-slate-400">
            {fmtInt(r.n_rows)} rows · {r.n_columns} columns · {fmtInt(r.n_units)} engines
            {r.cycles_per_unit?.min != null && ` · ${fmtNum(r.cycles_per_unit.min, 0)}–${fmtNum(r.cycles_per_unit.max, 0)} cycles/engine`}
          </div>
          <ul className="mt-2 space-y-1">
            {r.issues.length === 0 && <li className="text-mint-300">All checks passed</li>}
            {r.issues.map((i, k) => (
              <li key={k} className={i.severity === "error" ? "text-alarm-300" : i.severity === "warning" ? "text-solar-300" : "text-slate-400"}>
                <b className="uppercase">{i.severity}</b> · {i.check}: {i.message}
              </li>
            ))}
          </ul>
        </div>
      ))}
    </div>
  );
}

export default function DataPage() {
  const { subset, datasets, refreshDatasets } = useAppState();
  const [quality, setQuality] = useState<Record<string, QualityReport> | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const [activeRun, setActiveRun] = useState<TrainingRun | null>(null);
  const runs = useAsync(() => api.runs(subset), [subset]);
  const reloadRuns = runs.reload;
  const files = useRef<{ train?: File; test?: File; rul?: File }>({});
  const current = datasets.find((d) => d.subset === subset);

  useEffect(() => {
    setQuality(null);
    setError(null);
  }, [subset]);

  useEffect(() => {
    if (!activeRun || activeRun.status === "succeeded" || activeRun.status === "failed") return;
    const t = setInterval(async () => {
      const r = await api.run(activeRun.id);
      setActiveRun(r);
      if (r.status === "succeeded" || r.status === "failed") {
        refreshDatasets();
        reloadRuns();
      }
    }, 2000);
    return () => clearInterval(t);
  }, [activeRun, refreshDatasets, reloadRuns]);

  const act = async (label: string, fn: () => Promise<void>) => {
    setBusy(label);
    setError(null);
    try {
      await fn();
    } catch (e) {
      setError(e as Error);
      const body = (e as ApiError).body as { reports?: Record<string, QualityReport> } | undefined;
      if (body?.reports) setQuality(body.reports);
    } finally {
      setBusy(null);
    }
  };

  return (
    <>
      <PageHeader eyebrow="Data hangar" title={<>Ingest, validate &amp; <span className="grad-text">train</span></>}
        description="Acquire and validate NASA C-MAPSS data, inspect quality reports, and (re)train both models. Invalid data is rejected with a report, never silently ignored." />
      {error && <div className="mb-4"><ErrorState error={error} /></div>}

      <Card title="Datasets">
        <div className="overflow-x-auto">
          <table className="w-full">
            <thead>
              <tr className="border-b border-line/[0.08]">
                <th className="th">Subset</th><th className="th">Conditions</th><th className="th">Fault modes</th>
                <th className="th">Train / test engines</th><th className="th">Files</th><th className="th">Models</th>
                <th className="th">Test RMSE (LGBM / LSTM)</th>
              </tr>
            </thead>
            <tbody>
              {datasets.map((d) => (
                <tr key={d.subset} className={`border-b border-line/[0.06] ${d.subset === subset ? "bg-ion-400/[0.07]" : ""}`}>
                  <td className="td font-mono">{d.subset}</td>
                  <td className="td">{d.facts.conditions}</td>
                  <td className="td">{d.facts.fault_modes}</td>
                  <td className="td tabular-nums">{d.facts.train_units} / {d.facts.test_units}</td>
                  <td className="td">{d.files_present ? <span className="text-mint-300">present</span> : <span className="text-solar-300">missing</span>}</td>
                  <td className="td">{d.trained ? <span className="text-mint-300">trained · champion {MODEL_LABEL[d.champion ?? ""]}</span> : <span className="text-slate-500">not trained</span>}</td>
                  <td className="td tabular-nums">{d.test_rmse ? `${fmtNum(d.test_rmse.lightgbm, 2)} / ${fmtNum(d.test_rmse.lstm, 2)}` : "–"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="mt-4 flex flex-wrap gap-2">
          <button className="btn-ghost" disabled={!!busy}
            onClick={() => act("download", async () => { await api.download(["FD001", "FD002", "FD003", "FD004"]); await refreshDatasets(); })}>
            {busy === "download" ? <Loader2 className="h-4 w-4 animate-spin" /> : <CloudDownload className="h-4 w-4" />} Download C-MAPSS
          </button>
          <button className="btn-ghost" disabled={!!busy || !current?.files_present}
            onClick={() => act("quality", async () => setQuality(await api.quality(subset)))}>
            {busy === "quality" ? <Loader2 className="h-4 w-4 animate-spin" /> : <ShieldCheck className="h-4 w-4" />} Validate {subset}
          </button>
          <button className="btn-primary" disabled={!!busy || !current?.files_present || (activeRun?.status === "running")}
            onClick={() => act("train", async () => {
              const { run_id } = await api.train(subset);
              setActiveRun(await api.run(run_id));
            })}>
            <Cpu className="h-4 w-4" /> Train {subset}
          </button>
        </div>
        {activeRun && (
          <div className="mt-4 rounded-xl border border-line/10 p-3 text-sm">
            <div className="mb-2 flex justify-between text-xs text-slate-400">
              <span>Run #{activeRun.id} · {activeRun.status} · {activeRun.stage}</span>
              <span>{Math.round(activeRun.progress * 100)}%</span>
            </div>
            <div className="h-2 overflow-hidden rounded bg-ink-800">
              <div className={`h-full ${activeRun.status === "failed" ? "bg-alarm-500" : "bg-gradient-to-r from-ion-400 via-plasma-400 to-coral-400"} transition-all duration-700`} style={{ width: `${activeRun.progress * 100}%` }} />
            </div>
            {activeRun.error && <pre className="mt-2 max-h-40 overflow-auto whitespace-pre-wrap text-xs text-alarm-300">{activeRun.error}</pre>}
          </div>
        )}
        <Explain>
          Source: <a className="text-ion-300 underline" href="https://data.nasa.gov/dataset/c-mapss-aircraft-engine-simulator-data" target="_blank" rel="noreferrer">NASA C-MAPSS</a>.
          The downloader tries the official archive first, then public mirrors of the unmodified files, and verifies row
          and engine counts against the official readme. Training on CPU takes roughly 3–10 minutes per subset.
        </Explain>
      </Card>

      {quality && (
        <Card className="mt-4" title={`Data-quality report · ${subset}`}>
          <QualityView reports={quality} />
        </Card>
      )}

      <div className="mt-4 grid gap-4 xl:grid-cols-2">
        <Card title={`Upload custom data for ${subset}`} subtitle="Whitespace-separated C-MAPSS format: unit, cycle, 3 settings, 21 sensors">
          <div className="grid gap-3">
            {(["train", "test", "rul"] as const).map((k) => (
              <label key={k}>
                <span className="label">{k === "rul" ? "RUL labels (one per test engine)" : `${k} file`}</span>
                <input type="file" accept=".txt,.csv" className="input file:mr-3 file:rounded file:border-0 file:bg-ion-400/10 file:px-2 file:py-1 file:text-ion-300"
                  onChange={(e) => { files.current[k] = e.target.files?.[0]; }} />
              </label>
            ))}
            <button className="btn-ghost w-fit" disabled={!!busy}
              onClick={() => act("upload", async () => {
                const f = files.current;
                if (!f.train || !f.test || !f.rul) throw new Error("Select all three files.");
                const res = await api.upload(subset, { train: f.train, test: f.test, rul: f.rul });
                setQuality(res.reports);
                await refreshDatasets();
              })}>
              {busy === "upload" ? <Loader2 className="h-4 w-4 animate-spin" /> : <Upload className="h-4 w-4" />} Validate &amp; upload
            </button>
          </div>
          <Explain>
            Files are checked for column structure, non-numeric/infinite values, missing values, duplicate and
            conflicting records, engine-id/cycle integrity, and label count. Files replace the current subset only if
            every check passes without errors.
          </Explain>
        </Card>

        <Card title="Training history" subtitle={`Runs for ${subset}, including CLI runs imported at API start-up`}>
          {runs.loading ? <Loader2 className="h-4 w-4 animate-spin" /> : runs.error ? <ErrorState error={runs.error} /> : (
            <div className="max-h-72 overflow-auto">
              <table className="w-full text-xs">
                <thead><tr className="border-b border-line/[0.08]"><th className="th">Run</th><th className="th">Status</th><th className="th">Started</th><th className="th">Champion</th></tr></thead>
                <tbody>
                  {(runs.data ?? []).map((r) => (
                    <tr key={r.id} className="border-b border-line/[0.06]">
                      <td className="td">#{r.id}</td>
                      <td className="td">
                        {r.status === "failed" ? <span className="inline-flex items-center gap-1 text-alarm-300"><FileWarning className="h-3 w-3" />failed</span>
                          : <span className={r.status === "succeeded" ? "text-mint-300" : "text-ion-300"}>{r.status}</span>}
                        {r.stage && r.status !== "succeeded" ? ` · ${r.stage}` : ""}
                      </td>
                      <td className="td text-slate-400">{new Date(r.started_at).toLocaleString()}</td>
                      <td className="td">{r.champion ? MODEL_LABEL[r.champion] : "–"}</td>
                    </tr>
                  ))}
                  {runs.data?.length === 0 && <tr><td className="td text-slate-500" colSpan={4}>No runs yet</td></tr>}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      </div>
    </>
  );
}
