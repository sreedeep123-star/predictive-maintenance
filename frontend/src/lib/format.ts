export const fmtNum = (v: number | null | undefined, digits = 1): string =>
  v == null || !Number.isFinite(v) ? "–" : v.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits });

export const fmtInt = (v: number | null | undefined): string =>
  v == null || !Number.isFinite(v) ? "–" : Math.round(v).toLocaleString();

export const fmtPct = (v: number | null | undefined, digits = 1): string =>
  v == null || !Number.isFinite(v) ? "–" : `${(v * 100).toFixed(digits)}%`;

export const fmtMoney = (v: number | null | undefined, compact = true): string => {
  if (v == null || !Number.isFinite(v)) return "–";
  return new Intl.NumberFormat(undefined, {
    style: "currency",
    currency: "USD",
    notation: compact && Math.abs(v) >= 10_000 ? "compact" : "standard",
    maximumFractionDigits: compact && Math.abs(v) >= 10_000 ? 1 : 0,
  }).format(v);
};

export const THEME = {
  ion: "#2f6bff",
  plasma: "#8b5cf6",
  coral: "#ff4fa3",
  mint: "#10b981",
  solar: "#f5a300",
  flare: "#f97316",
  alarm: "#f03a5f",
  muted: "#6f7a9c",
  grid: "#e3e8f5",
  surface: "#ffffff",
} as const;

export const RISK_COLORS: Record<string, string> = {
  critical: THEME.alarm,
  high: THEME.flare,
  medium: THEME.solar,
  low: THEME.mint,
};

export const MODEL_LABEL: Record<string, string> = { lightgbm: "LightGBM", lstm: "LSTM" };
export const MODEL_COLORS: Record<string, string> = { lightgbm: THEME.plasma, lstm: THEME.ion };

export const SERIES_COLORS = [
  "#2f6bff", "#8b5cf6", "#f97316", "#f5a300", "#ff4fa3", "#06b6d4", "#16a34a", "#e11d48",
  "#0ea5e9", "#a855f7", "#fb923c", "#ca8a04", "#db2777", "#0891b2", "#65a30d", "#be123c",
];

/** Diverging scale for values in [-1, 1] over the light surface: blue (negative) – white – coral/red (positive). */
export function divergingColor(v: number): string {
  const t = Math.max(-1, Math.min(1, v));
  const a = Math.abs(t);
  const [r, g, b] = t >= 0 ? [240, 58, 95] : [47, 107, 255];
  const base = [243, 246, 255];
  const mix = (c: number, i: number) => Math.round(base[i] + (c - base[i]) * a);
  return `rgb(${mix(r, 0)}, ${mix(g, 1)}, ${mix(b, 2)})`;
}
