import { AlertTriangle, Info } from "lucide-react";
import { useEffect, useRef, useState, type CSSProperties, type MouseEvent, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { ApiError } from "../api";
import { RISK_COLORS, THEME } from "../lib/format";

function trackPointer(e: MouseEvent<HTMLElement>) {
  const r = e.currentTarget.getBoundingClientRect();
  e.currentTarget.style.setProperty("--mx", `${e.clientX - r.left}px`);
  e.currentTarget.style.setProperty("--my", `${e.clientY - r.top}px`);
}

export function Card({ title, subtitle, actions, children, className = "", delay = 0, icon }: {
  title?: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
  delay?: number;
  icon?: ReactNode;
}) {
  return (
    <section className={`card card-spot animate-rise ${className}`} style={{ animationDelay: `${delay}ms` }} onMouseMove={trackPointer}>
      {(title || actions) && (
        <header className="relative mb-4 flex flex-wrap items-start justify-between gap-3">
          <div className="flex items-start gap-2.5">
            {icon && <span className="mt-0.5 rounded-lg bg-ion-400/10 p-1.5 text-ion-300">{icon}</span>}
            <div>
              {title && <h2 className="text-[15px] font-semibold text-slate-100">{title}</h2>}
              {subtitle && <p className="mt-0.5 text-xs text-slate-500">{subtitle}</p>}
            </div>
          </div>
          {actions}
        </header>
      )}
      <div className="relative">{children}</div>
    </section>
  );
}

/** Eases a number from its previous value to the new one. */
export function Counter({ value, format = (v) => v.toFixed(0), duration = 900 }: {
  value: number | null | undefined;
  format?: (v: number) => string;
  duration?: number;
}) {
  const [shown, setShown] = useState(0);
  const from = useRef(0);
  useEffect(() => {
    if (value == null || !Number.isFinite(value)) return;
    const start = performance.now();
    const a = from.current;
    let raf = 0;
    const tick = (t: number) => {
      const k = Math.min(1, (t - start) / duration);
      const eased = 1 - Math.pow(1 - k, 3);
      const v = a + (value - a) * eased;
      setShown(v);
      if (k < 1) raf = requestAnimationFrame(tick);
      else from.current = value;
    };
    raf = requestAnimationFrame(tick);
    return () => { cancelAnimationFrame(raf); from.current = value; };
  }, [value, duration]);
  if (value == null || !Number.isFinite(value)) return <>–</>;
  return <>{format(shown)}</>;
}

const TONES = {
  default: { text: "text-slate-100", glow: "transparent", bar: "from-slate-500/50" },
  good: { text: "text-mint-300", glow: "rgba(16,185,129,0.18)", bar: "from-mint-400" },
  bad: { text: "text-alarm-300", glow: "rgba(240,58,95,0.2)", bar: "from-alarm-400" },
  warn: { text: "text-solar-300", glow: "rgba(245,163,0,0.2)", bar: "from-solar-500" },
  info: { text: "text-plasma-300", glow: "rgba(139,92,246,0.2)", bar: "from-plasma-400" },
  brand: { text: "text-ion-300", glow: "rgba(47,107,255,0.2)", bar: "from-ion-400" },
} as const;

export function Stat({ label, value, hint, tone = "default", icon, delay = 0 }: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  tone?: keyof typeof TONES;
  icon?: ReactNode;
  delay?: number;
}) {
  const t = TONES[tone];
  return (
    <div className="card card-spot group flex animate-rise flex-col gap-1.5 hover:-translate-y-0.5" style={{ animationDelay: `${delay}ms` }}
      onMouseMove={trackPointer}>
      <div className={`absolute inset-x-0 top-0 h-[3px] bg-gradient-to-r ${t.bar} to-transparent opacity-90`} />
      <div className="flex items-center justify-between text-[10.5px] font-semibold uppercase tracking-[0.12em] text-slate-500">
        {label}
        {icon && <span className="rounded-lg bg-line/[0.04] p-1.5 text-slate-400 transition-colors group-hover:text-ion-300">{icon}</span>}
      </div>
      <div className={`font-display text-[1.9rem] font-semibold leading-none tabular-nums ${t.text}`} style={{ textShadow: `0 4px 22px ${t.glow}` }}>
        {value}
      </div>
      {hint && <div className="text-xs text-slate-500">{hint}</div>}
    </div>
  );
}

export function RiskBadge({ level }: { level: string }) {
  const c = RISK_COLORS[level] ?? "#94a3b8";
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-[11px] font-semibold capitalize"
      style={{ color: c, backgroundColor: `${c}17`, border: `1px solid ${c}45` }}>
      <span className="relative flex h-1.5 w-1.5">
        {level === "critical" && <span className="absolute inline-flex h-full w-full animate-pulse-ring rounded-full" style={{ background: c }} />}
        <span className="relative inline-flex h-1.5 w-1.5 rounded-full" style={{ background: c }} />
      </span>
      {level}
    </span>
  );
}

export function TurbineMark({ size = 22, spinning = true, fast = false }: { size?: number; spinning?: boolean; fast?: boolean }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" className={spinning ? (fast ? "animate-spin-fast" : "animate-spin-slow") : ""}>
      <circle cx="16" cy="16" r="14.5" fill="none" stroke="currentColor" strokeOpacity="0.35" strokeWidth="1.5" />
      {Array.from({ length: 8 }, (_, i) => (
        <path key={i} d="M16 16 C 17.5 11, 19 7, 16 2.5 C 15 7, 14.5 11, 16 16Z" fill="currentColor"
          fillOpacity={0.55 + (i % 2) * 0.35} transform={`rotate(${i * 45} 16 16)`} />
      ))}
      <circle cx="16" cy="16" r="3" fill="#ffffff" stroke="currentColor" strokeWidth="1.5" />
    </svg>
  );
}

export function Loading({ label = "Loading" }: { label?: string }) {
  return (
    <div className="flex flex-col gap-4 py-6">
      <div className="flex items-center gap-3 text-sm text-slate-400">
        <span className="text-ion-400"><TurbineMark size={26} fast /></span> {label}…
      </div>
      <div className="stat-grid">
        {Array.from({ length: 4 }, (_, i) => (
          <div key={i} className="relative h-24 overflow-hidden rounded-2xl border border-line/[0.05] bg-ink-900/60">
            <div className="absolute inset-0 animate-sweep bg-gradient-to-r from-transparent via-line/[0.04] to-transparent" />
          </div>
        ))}
      </div>
    </div>
  );
}

export function ErrorState({ error }: { error: Error }) {
  const notTrained = error instanceof ApiError && error.status === 404 &&
    (error.body as { code?: string } | undefined)?.code === "not_trained";
  return (
    <div className="card border-alarm-400/30 bg-alarm-400/5">
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 text-alarm-400" />
        <div className="text-sm">
          <p className="font-medium text-alarm-300">{notTrained ? "Models not trained yet" : "Something went wrong"}</p>
          <p className="mt-1 text-slate-400">{error.message}</p>
          {notTrained && <Link to="/data" className="btn-primary mt-3">Go to Data &amp; Training</Link>}
        </div>
      </div>
    </div>
  );
}

/** Collapsible explanation so dense pages stay scannable. */
export function Explain({ children, defaultOpen = false }: { children: ReactNode; defaultOpen?: boolean }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="mt-3 rounded-xl border border-plasma-400/15 bg-plasma-400/[0.04] text-xs leading-relaxed text-slate-300">
      <button onClick={() => setOpen(!open)} className="flex w-full items-center gap-2 px-3 py-2 text-left text-plasma-300 hover:text-plasma-200">
        <Info className="h-3.5 w-3.5 shrink-0" />
        <span className="font-medium">{open ? "Hide explanation" : "What am I looking at?"}</span>
        <span className={`ml-auto transition-transform duration-300 ${open ? "rotate-180" : ""}`}>▾</span>
      </button>
      <div className={`grid transition-all duration-300 ${open ? "grid-rows-[1fr] opacity-100" : "grid-rows-[0fr] opacity-0"}`}>
        <div className="overflow-hidden"><div className="px-3 pb-3">{children}</div></div>
      </div>
    </div>
  );
}

export function PageHeader({ title, eyebrow, description, actions }: { title: ReactNode; eyebrow?: string; description?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="mb-6 flex animate-rise flex-wrap items-end justify-between gap-4">
      <div>
        {eyebrow && (
          <div className="mb-1.5 inline-flex items-center gap-2 font-mono text-[10.5px] uppercase tracking-[0.25em] text-ion-400">
            <span className="h-px w-6 bg-ion-400" /> {eyebrow}
          </div>
        )}
        <h1 className="text-[28px] font-semibold leading-tight text-slate-50">{title}</h1>
        {description && <p className="mt-1.5 max-w-3xl text-sm text-slate-400">{description}</p>}
      </div>
      {actions}
    </div>
  );
}

export function Segmented<T extends string | number>({ options, value, onChange, size = "md" }: {
  options: { value: T; label: ReactNode; dot?: string; title?: string }[];
  value: T;
  onChange: (v: T) => void;
  size?: "sm" | "md";
}) {
  return (
    <div className="inline-flex max-w-full flex-wrap rounded-xl border border-line/10 bg-ink-900/80 p-0.5 shadow-sm">
      {options.map((o) => {
        const on = o.value === value;
        return (
          <button key={String(o.value)} title={o.title} onClick={() => onChange(o.value)}
            className={`relative flex items-center gap-1.5 rounded-[10px] font-medium transition-all duration-200 ${size === "sm" ? "px-2.5 py-1 text-[11px]" : "px-3 py-1.5 text-xs"} ${
              on ? "bg-gradient-to-r from-ion-400 to-plasma-400 text-white shadow-[0_4px_14px_-4px_rgba(110,80,255,0.7)]" : "text-slate-400 hover:bg-ion-400/10 hover:text-ion-300"}`}>
            {o.dot && <span className="h-1.5 w-1.5 rounded-full" style={{ background: o.dot }} />}
            {o.label}
          </button>
        );
      })}
    </div>
  );
}

export function Slider({ label, value, min, max, step = 1, onChange, format = (v) => String(v) }: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (v: number) => void;
  format?: (v: number) => string;
}) {
  const pct = ((value - min) / (max - min)) * 100;
  return (
    <label className="block">
      <div className="mb-1.5 flex items-baseline justify-between">
        <span className="label mb-0">{label}</span>
        <span className="font-mono text-xs text-ion-200">{format(value)}</span>
      </div>
      <input type="range" className="slider" min={min} max={max} step={step} value={value}
        style={{ "--pct": `${pct}%` } as CSSProperties}
        onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  );
}

/** Ring gauge: `value` of `max`, optional uncertainty band [lo, hi]. */
export function RadialGauge({ value, max, color, lo, hi, size = 180, label, sub }: {
  value: number;
  max: number;
  color: string;
  lo?: number;
  hi?: number;
  size?: number;
  label?: ReactNode;
  sub?: ReactNode;
}) {
  const r = size / 2 - 14;
  const c = 2 * Math.PI * r;
  const cBand = 2 * Math.PI * (r + 11);
  const sweep = 0.75;
  const frac = (v: number) => Math.max(0, Math.min(1, v / max));
  const [anim, setAnim] = useState(0);
  useEffect(() => {
    const id = requestAnimationFrame(() => setAnim(Math.max(0, Math.min(1, value / max))));
    return () => cancelAnimationFrame(id);
  }, [value, max]);
  const arc = (f: number) => `${c * sweep * f} ${c}`;
  const rot = `rotate(135 ${size / 2} ${size / 2})`;
  const gid = `gauge-${color.replace(/[^a-z0-9]/gi, "")}`;
  return (
    <div className="relative" style={{ width: size, height: size }}>
      <svg width={size} height={size}>
        <defs>
          <linearGradient id={gid} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity={0.55} />
            <stop offset="100%" stopColor={color} />
          </linearGradient>
        </defs>
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={THEME.grid} strokeWidth={12}
          strokeDasharray={arc(1)} strokeLinecap="round" transform={rot} />
        {lo != null && hi != null && (
          <circle cx={size / 2} cy={size / 2} r={r + 11} fill="none" stroke={color} strokeOpacity={0.4} strokeWidth={3}
            strokeDasharray={`${cBand * sweep * (frac(hi) - frac(lo))} ${cBand * 2}`} strokeDashoffset={-cBand * sweep * frac(lo)}
            transform={rot} strokeLinecap="round" />
        )}
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={`url(#${gid})`} strokeWidth={12}
          strokeDasharray={arc(anim)} strokeLinecap="round" transform={rot}
          style={{ transition: "stroke-dasharray 1.1s cubic-bezier(.2,.8,.2,1)", filter: `drop-shadow(0 0 8px ${color}88)` }} />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
        {label}
        {sub && <div className="mt-1 text-[11px] text-slate-500">{sub}</div>}
      </div>
    </div>
  );
}

export const axisProps = {
  stroke: "#cfd7ec",
  tick: { fill: "#5d6890", fontSize: 11 },
  tickLine: false,
} as const;

export const gridProps = { stroke: THEME.grid, strokeDasharray: "2 6" } as const;

export const tooltipStyle = {
  contentStyle: {
    background: "rgba(255,255,255,0.97)", border: "1px solid rgba(47,107,255,0.3)", borderRadius: 12, fontSize: 12,
    boxShadow: "0 14px 34px -12px rgba(36,60,160,0.35)", color: "#1b2652",
  },
  labelStyle: { color: "#111a3f", fontWeight: 600 },
  itemStyle: { color: "#34416b" },
  cursor: { fill: "rgba(47,107,255,0.07)", stroke: "rgba(47,107,255,0.35)" },
} as const;
