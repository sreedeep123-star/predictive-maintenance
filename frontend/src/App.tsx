import { BarChart3, CalendarClock, Command, Database, Gauge, Microscope } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router-dom";
import type { ModelName } from "./api";
import { CommandPalette } from "./components/CommandPalette";
import { Segmented, TurbineMark } from "./components/ui";
import { THEME } from "./lib/format";
import DataPage from "./pages/DataPage";
import EdaPage from "./pages/EdaPage";
import EnginePage from "./pages/EnginePage";
import FleetPage from "./pages/FleetPage";
import ModelsPage from "./pages/ModelsPage";
import SchedulePage from "./pages/SchedulePage";
import { useAppState } from "./state";

const NAV = [
  { to: "/", label: "Fleet Radar", sub: "live risk across engines", icon: Gauge },
  { to: "/schedule", label: "Mission Planner", sub: "cost-optimal maintenance", icon: CalendarClock },
  { to: "/models", label: "Model Lab", sub: "accuracy & explainability", icon: BarChart3 },
  { to: "/eda", label: "Signal Explorer", sub: "exploratory analysis", icon: Microscope },
  { to: "/data", label: "Data Hangar", sub: "ingest, validate, train", icon: Database },
];

export default function App() {
  const { subset, setSubset, model, setModel, datasets, apiOnline } = useAppState();
  const [paletteOpen, setPaletteOpen] = useState(false);
  const location = useLocation();
  const closePalette = useCallback(() => setPaletteOpen(false), []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((o) => !o);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const trainedCount = datasets.filter((d) => d.trained).length;

  return (
    <div className="flex min-h-screen">
      <aside className="sticky top-0 hidden h-screen w-[220px] shrink-0 flex-col border-r border-line/[0.08] bg-ink-900/70 p-3 backdrop-blur-xl lg:flex xl:w-[244px] xl:p-4">
        <div className="mb-8 flex items-center gap-3 px-2 pt-1">
          <div className="relative rounded-xl bg-gradient-to-br from-ion-400 to-plasma-400 p-2 text-white shadow-[0_8px_22px_-6px_rgba(110,80,255,0.7)]">
            <TurbineMark size={24} spinning={apiOnline !== false} />
          </div>
          <div>
            <div className="font-display text-[17px] font-bold tracking-tight text-slate-50">
              Turbine<span className="grad-text">IQ</span>
            </div>
            <div className="font-mono text-[10px] uppercase tracking-[0.18em] text-slate-500">Predictive ops console</div>
          </div>
        </div>

        <nav className="flex flex-col gap-1">
          {NAV.map(({ to, label, sub, icon: Icon }) => (
            <NavLink key={to} to={to} end={to === "/"}
              className={({ isActive }) =>
                `group relative flex items-center gap-3 rounded-xl px-3 py-2.5 transition-all duration-200 ${
                  isActive ? "bg-gradient-to-r from-ion-400/15 via-plasma-400/5 to-transparent text-ion-300" : "text-slate-400 hover:bg-line/[0.03] hover:text-slate-200"}`}>
              {({ isActive }) => (
                <>
                  <span className={`absolute left-0 top-1/2 h-6 w-[3px] -translate-y-1/2 rounded-r-full bg-gradient-to-b from-ion-400 to-plasma-400 transition-all duration-300 ${
                    isActive ? "opacity-100 shadow-[0_0_12px_rgba(47,107,255,0.7)]" : "opacity-0"}`} />
                  <Icon className={`h-[18px] w-[18px] transition-transform duration-200 group-hover:scale-110 ${isActive ? "text-ion-300" : ""}`} />
                  <div className="leading-tight">
                    <div className="text-sm font-medium">{label}</div>
                    <div className="text-[10.5px] text-slate-500">{sub}</div>
                  </div>
                </>
              )}
            </NavLink>
          ))}
        </nav>

        <div className="mt-auto space-y-3">
          <div className="rounded-xl border border-line/[0.06] bg-ink-900/60 p-3">
            <div className="mb-2 flex items-center justify-between font-mono text-[10px] uppercase tracking-[0.18em] text-slate-500">
              Fleets trained <span className="text-ion-300">{trainedCount}/4</span>
            </div>
            <div className="grid grid-cols-4 gap-1.5">
              {["FD001", "FD002", "FD003", "FD004"].map((s) => {
                const d = datasets.find((x) => x.subset === s);
                return (
                  <button key={s} onClick={() => setSubset(s)} title={`${s}${d?.trained ? " · trained" : ""}`}
                    className={`h-1.5 rounded-full transition-all ${s === subset ? "ring-2 ring-ion-300/40" : ""}`}
                    style={{ background: d?.trained ? THEME.mint : d?.files_present ? THEME.solar : "#bcc7e0" }} />
                );
              })}
            </div>
          </div>
          <p className="px-1 text-[10.5px] leading-relaxed text-slate-600">
            NASA C-MAPSS turbofan degradation data. Every figure is computed live from trained models.
          </p>
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col overflow-x-clip">
        <header className="sticky top-0 z-20 flex flex-wrap items-center gap-3 border-b border-line/[0.05] bg-ink-900/80 px-4 py-2.5 backdrop-blur-xl md:px-6">
          <nav className="flex gap-1 lg:hidden">
            {NAV.map(({ to, icon: Icon, label }) => (
              <NavLink key={to} to={to} end={to === "/"} title={label}
                className={({ isActive }) => `rounded-lg p-2 ${isActive ? "bg-ion-400/15 text-ion-300" : "text-slate-400"}`}>
                <Icon className="h-4 w-4" />
              </NavLink>
            ))}
          </nav>
          <Segmented
            value={subset}
            onChange={setSubset}
            options={["FD001", "FD002", "FD003", "FD004"].map((s) => {
              const d = datasets.find((x) => x.subset === s);
              return {
                value: s, label: s,
                dot: d?.trained ? THEME.mint : d?.files_present ? THEME.solar : "#bcc7e0",
                title: d ? `${d.facts.conditions} condition(s), ${d.facts.fault_modes} fault mode(s)${d.trained ? " · trained" : ""}` : s,
              };
            })}
          />
          <Segmented<string>
            size="sm"
            value={model ?? "champion"}
            onChange={(v) => setModel(v === "champion" ? null : (v as ModelName))}
            options={[
              { value: "champion", label: "★ Champion" },
              { value: "lstm", label: "LSTM", dot: THEME.ion },
              { value: "lightgbm", label: "LightGBM", dot: THEME.plasma },
            ]}
          />
          <button onClick={() => setPaletteOpen(true)}
            className="ml-auto flex items-center gap-2 rounded-xl border border-line/10 bg-ink-900/60 px-3 py-1.5 text-xs text-slate-500 transition-colors hover:border-ion-400/40 hover:text-slate-300">
            <Command className="h-3.5 w-3.5" /> <span className="hidden 2xl:inline">Jump to engine or page…</span><span className="kbd">Ctrl K</span>
          </button>
          <div className="flex items-center gap-2 rounded-full border border-line/10 px-3 py-1 text-[11px] text-slate-400">
            <span className="relative flex h-2 w-2">
              {apiOnline && <span className="absolute inline-flex h-full w-full animate-pulse-ring rounded-full bg-mint-400" />}
              <span className={`relative inline-flex h-2 w-2 rounded-full ${apiOnline ? "bg-mint-400" : apiOnline === false ? "bg-alarm-400" : "bg-slate-500"}`} />
            </span>
            <span className="hidden sm:inline">{apiOnline ? "Telemetry online" : apiOnline === false ? "API offline" : "Connecting…"}</span>
          </div>
        </header>

        <main key={location.pathname + subset} className="mx-auto w-full min-w-0 max-w-[1500px] flex-1 p-4 md:p-6">
          <Routes>
            <Route path="/" element={<FleetPage />} />
            <Route path="/engine/:unit" element={<EnginePage />} />
            <Route path="/schedule" element={<SchedulePage />} />
            <Route path="/models" element={<ModelsPage />} />
            <Route path="/eda" element={<EdaPage />} />
            <Route path="/data" element={<DataPage />} />
          </Routes>
        </main>
      </div>

      <CommandPalette open={paletteOpen} onClose={closePalette}
        pages={NAV.map(({ to, label, icon: Icon }) => ({ to, label, icon: <Icon className="h-4 w-4" /> }))} />
    </div>
  );
}
