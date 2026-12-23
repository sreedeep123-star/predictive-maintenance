import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { Contribution, HistBin } from "../api";
import { divergingColor, fmtNum, THEME } from "../lib/format";
import { axisProps, gridProps, tooltipStyle } from "./ui";

export function Histogram({ bins, color = THEME.ion, height = 220, xLabel }: {
  bins: HistBin[];
  color?: string;
  height?: number;
  xLabel?: string;
}) {
  const data = bins.map((b) => ({ x: b.bin_mid, count: b.count, range: `${fmtNum(b.bin_start)} – ${fmtNum(b.bin_end)}` }));
  const gid = `hist-${color.replace(/[^a-z0-9]/gi, "")}`;
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} barCategoryGap={1}>
        <defs>
          <linearGradient id={gid} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity={0.95} />
            <stop offset="100%" stopColor={color} stopOpacity={0.3} />
          </linearGradient>
        </defs>
        <CartesianGrid {...gridProps} vertical={false} />
        <XAxis dataKey="x" {...axisProps} tickFormatter={(v) => fmtNum(v, 0)}
          label={xLabel ? { value: xLabel, position: "insideBottom", offset: -2, fill: THEME.muted, fontSize: 11 } : undefined} />
        <YAxis {...axisProps} width={40} />
        <Tooltip {...tooltipStyle} labelFormatter={(_, p) => p?.[0]?.payload?.range ?? ""} />
        <Bar dataKey="count" fill={`url(#${gid})`} radius={[3, 3, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}

/** Signed contributions: negative (alarm) shortens predicted life, positive (blue) extends it. */
export function ContributionBars({ items, height = 320, unit = "cycles", onSelect, selected }: {
  items: Contribution[];
  height?: number;
  unit?: string;
  onSelect?: (feature: string) => void;
  selected?: string[];
}) {
  const data = items.slice(0, 12).map((c) => ({ ...c, label: c.feature }));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} layout="vertical" margin={{ left: 10, right: 20 }}>
        <CartesianGrid {...gridProps} horizontal={false} />
        <XAxis type="number" {...axisProps} tickFormatter={(v) => fmtNum(v, 0)} />
        <YAxis type="category" dataKey="label" {...axisProps} width={52} />
        <Tooltip
          {...tooltipStyle}
          formatter={(v: number) => [`${v > 0 ? "+" : ""}${fmtNum(v, 2)} ${unit}`, "contribution"]}
          labelFormatter={(l, p) => `${l} · ${p?.[0]?.payload?.description ?? ""}`}
        />
        <Bar dataKey="contribution" radius={4} cursor={onSelect ? "pointer" : undefined}
          onClick={(d) => onSelect?.((d as unknown as { feature: string }).feature)}>
          {data.map((d) => (
            <Cell key={d.feature} fill={d.contribution < 0 ? THEME.alarm : THEME.ion}
              fillOpacity={!selected || selected.includes(d.feature) ? 0.95 : 0.35} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function Heatmap({ rows, cols, values, maxAbs, cellH = 18, format = (v: number) => fmtNum(v, 2) }: {
  rows: string[];
  cols: (string | number)[];
  values: number[][];
  maxAbs?: number;
  cellH?: number;
  format?: (v: number) => string;
}) {
  const m = maxAbs ?? Math.max(1e-9, ...values.flat().map((v) => Math.abs(v)));
  const [hover, setHover] = useState<[number, number] | null>(null);
  return (
    <div>
      <div className="mb-2 h-5 font-mono text-[11px] text-slate-400">
        {hover ? (
          <>
            <span className="text-ion-300">{rows[hover[0]]}</span> × <span className="text-plasma-300">{cols[hover[1]]}</span>
            {" = "}<span className="text-slate-100">{format(values[hover[0]][hover[1]])}</span>
          </>
        ) : <span className="text-slate-600">hover a cell to inspect</span>}
      </div>
      <div className="overflow-x-auto" onMouseLeave={() => setHover(null)}>
        <table className="border-separate" style={{ borderSpacing: 2 }}>
          <thead>
            <tr>
              <th />
              {cols.map((c, j) => (
                <th key={j} className={`px-0.5 text-[10px] font-normal transition-colors ${hover?.[1] === j ? "text-plasma-300" : "text-slate-600"}`}
                  style={{ writingMode: cols.length > 12 ? "vertical-rl" : undefined }}>
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={r}>
                <td className={`pr-2 text-right font-mono text-[11px] transition-colors ${hover?.[0] === i ? "text-ion-300" : "text-slate-500"}`}>{r}</td>
                {values[i].map((v, j) => {
                  const active = hover && (hover[0] === i || hover[1] === j);
                  return (
                    <td key={j} onMouseEnter={() => setHover([i, j])}
                      className="rounded-[3px] transition-transform duration-150 hover:scale-125"
                      style={{
                        background: divergingColor(v / m), height: cellH, minWidth: cellH,
                        opacity: hover && !active ? 0.5 : 1,
                        outline: hover?.[0] === i && hover?.[1] === j ? "1.5px solid #1b2652" : undefined,
                      }} />
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
