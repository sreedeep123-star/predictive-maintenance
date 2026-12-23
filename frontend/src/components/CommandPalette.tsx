import { CornerDownLeft, Search } from "lucide-react";
import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { useNavigate } from "react-router-dom";
import type { ModelName } from "../api";
import { useAppState } from "../state";

interface Action {
  id: string;
  group: string;
  label: string;
  hint?: string;
  icon?: ReactNode;
  run: () => void;
}

export function CommandPalette({ open, onClose, pages }: {
  open: boolean;
  onClose: () => void;
  pages: { to: string; label: string; icon: ReactNode }[];
}) {
  const navigate = useNavigate();
  const { subset, setSubset, setModel, datasets } = useAppState();
  const [query, setQuery] = useState("");
  const [active, setActive] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const nEngines = datasets.find((d) => d.subset === subset)?.facts.test_units ?? 0;

  useEffect(() => {
    if (open) {
      setQuery("");
      setActive(0);
      setTimeout(() => inputRef.current?.focus(), 10);
    }
  }, [open]);

  const actions = useMemo<Action[]>(() => {
    const go = (to: string) => () => { navigate(to); onClose(); };
    const list: Action[] = [
      ...pages.map((p) => ({ id: `page-${p.to}`, group: "Navigate", label: p.label, icon: p.icon, run: go(p.to) })),
      ...["FD001", "FD002", "FD003", "FD004"].map((s) => ({
        id: `ds-${s}`, group: "Dataset", label: `Switch to ${s}`, hint: s === subset ? "current" : undefined,
        run: () => { setSubset(s); onClose(); },
      })),
      ...([null, "lstm", "lightgbm"] as (ModelName | null)[]).map((m) => ({
        id: `model-${m}`, group: "Model", label: m ? `Use ${m === "lstm" ? "LSTM" : "LightGBM"} predictions` : "Use champion model",
        run: () => { setModel(m); onClose(); },
      })),
    ];
    const n = Number(query.replace(/[^0-9]/g, ""));
    if (query && Number.isInteger(n) && n >= 1 && n <= nEngines) {
      list.unshift({ id: `eng-${n}`, group: "Engine", label: `Open engine #${n}`, hint: subset, run: go(`/engine/${n}`) });
    }
    const q = query.toLowerCase().trim();
    return q ? list.filter((a) => a.id.startsWith("eng-") || `${a.group} ${a.label}`.toLowerCase().includes(q)) : list;
  }, [query, pages, subset, nEngines, navigate, onClose, setSubset, setModel]);

  useEffect(() => setActive(0), [query]);

  if (!open) return null;

  const onKey = (e: KeyboardEvent) => {
    if (e.key === "ArrowDown") { e.preventDefault(); setActive((a) => Math.min(actions.length - 1, a + 1)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setActive((a) => Math.max(0, a - 1)); }
    else if (e.key === "Enter") { actions[active]?.run(); }
    else if (e.key === "Escape") onClose();
  };

  let lastGroup = "";
  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center bg-line/40 p-4 pt-[12vh] backdrop-blur-sm" onClick={onClose}>
      <div className="w-full max-w-xl animate-rise overflow-hidden rounded-2xl border border-ion-400/25 bg-ink-900/95 shadow-[0_30px_80px_-20px_rgba(47,107,255,0.45)]"
        onClick={(e) => e.stopPropagation()}>
        <div className="flex items-center gap-3 border-b border-line/[0.06] px-4 py-3">
          <Search className="h-4 w-4 text-ion-400" />
          <input ref={inputRef} value={query} onChange={(e) => setQuery(e.target.value)} onKeyDown={onKey}
            placeholder={`Type an engine number (1–${nEngines}), a page, or a dataset…`}
            className="flex-1 bg-transparent text-sm text-slate-100 outline-none placeholder:text-slate-600" />
          <span className="kbd">Esc</span>
        </div>
        <div className="max-h-[50vh] overflow-auto p-2">
          {actions.length === 0 && <div className="px-3 py-6 text-center text-sm text-slate-500">No matches</div>}
          {actions.map((a, i) => {
            const header = a.group !== lastGroup ? a.group : null;
            lastGroup = a.group;
            return (
              <div key={a.id}>
                {header && <div className="px-3 pb-1 pt-2 font-mono text-[10px] uppercase tracking-[0.2em] text-slate-600">{header}</div>}
                <button onMouseEnter={() => setActive(i)} onClick={a.run}
                  className={`flex w-full items-center gap-3 rounded-xl px-3 py-2 text-left text-sm transition-colors ${
                    i === active ? "bg-ion-400/10 text-ion-300" : "text-slate-300"}`}>
                  <span className="text-slate-500">{a.icon}</span>
                  {a.label}
                  {a.hint && <span className="ml-auto text-[11px] text-slate-500">{a.hint}</span>}
                  {i === active && <CornerDownLeft className={`h-3.5 w-3.5 text-ion-400 ${a.hint ? "" : "ml-auto"}`} />}
                </button>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
