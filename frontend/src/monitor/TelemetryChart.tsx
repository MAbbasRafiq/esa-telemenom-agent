/**
 * Telemetry plot (hand-drawn SVG, no chart library):
 *   - one line per channel, values in standard deviations from the training average
 *   - detected events shaded by severity (click to open)
 *   - hover read-out of time and values
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { SEVERITY_STYLE, channelLabel, fmtDate, fmtTime, parseTs } from "./format";
import type { TelemetryResponse } from "./types";

const HEIGHT = 300;
const M = { left: 40, right: 14, top: 14, bottom: 30 };
const X_STEPS_MIN = [5, 10, 15, 30, 60, 120, 180, 360, 720, 1440, 2880, 10080];

function niceStep(span: number, target: number): number {
  const raw = span / target;
  const mag = 10 ** Math.floor(Math.log10(raw));
  for (const m of [1, 2, 2.5, 5, 10]) {
    if (m * mag >= raw) return m * mag;
  }
  return 10 * mag;
}

export default function TelemetryChart({
  data,
  colours,
  hidden,
  focusEventId,
  onSelectEvent,
  emptyText,
}: {
  data: TelemetryResponse | null;
  colours: Record<string, string>;
  hidden: Set<string>;
  focusEventId: number | null;
  onSelectEvent: (id: number) => void;
  emptyText: string;
}) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(800);
  const [hover, setHover] = useState<number | null>(null);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const obs = new ResizeObserver(([entry]) => setWidth(Math.max(320, entry.contentRect.width)));
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  const model = useMemo(() => {
    if (!data) return null;
    const x0 = parseTs(data.start);
    const x1 = parseTs(data.end);
    const times = data.timestamps.map(parseTs);
    const visible = data.series.filter((s) => !hidden.has(s.channel));
    let lo = Infinity;
    let hi = -Infinity;
    for (const s of visible) {
      for (const v of s.mean) {
        if (v != null) {
          lo = Math.min(lo, v);
          hi = Math.max(hi, v);
        }
      }
    }
    if (!Number.isFinite(lo)) {
      lo = -2;
      hi = 2;
    }
    const mid = (lo + hi) / 2;
    const half = Math.max((hi - lo) / 2 * 1.12, 1.5);
    return { x0, x1, times, visible, y0: mid - half, y1: mid + half };
  }, [data, hidden]);

  const innerW = width - M.left - M.right;
  const innerH = HEIGHT - M.top - M.bottom;

  if (!data || !model) {
    return (
      <div ref={wrapRef} className="flex h-[300px] items-center justify-center text-sm text-[var(--color-ink-muted)]">
        {emptyText}
      </div>
    );
  }

  const { x0, x1, times, visible, y0, y1 } = model;
  const X = (ms: number) => M.left + ((ms - x0) / Math.max(1, x1 - x0)) * innerW;
  const Y = (v: number) => M.top + (1 - (v - y0) / (y1 - y0)) * innerH;

  const yStep = niceStep(y1 - y0, 5);
  const yTicks: number[] = [];
  for (let v = Math.ceil(y0 / yStep) * yStep; v <= y1; v += yStep) yTicks.push(+v.toFixed(6));

  const spanMin = (x1 - x0) / 60000;
  const xStepMin = X_STEPS_MIN.find((s) => spanMin / s <= Math.max(3, innerW / 110)) ?? 10080;
  const xTicks: number[] = [];
  for (let t = Math.ceil(x0 / (xStepMin * 60000)) * xStepMin * 60000; t <= x1; t += xStepMin * 60000) xTicks.push(t);

  const path = (values: (number | null)[]) => {
    let d = "";
    let pen = false;
    values.forEach((v, i) => {
      if (v == null) {
        pen = false;
        return;
      }
      d += `${pen ? "L" : "M"}${X(times[i]).toFixed(1)} ${Y(Math.min(y1, Math.max(y0, v))).toFixed(1)}`;
      pen = true;
    });
    return d;
  };

  function onMove(e: React.MouseEvent<SVGRectElement>) {
    if (times.length === 0) return;
    const box = (e.currentTarget as SVGRectElement).getBoundingClientRect();
    const ms = x0 + ((e.clientX - box.left) / box.width) * (x1 - x0);
    let best = 0;
    for (let i = 1; i < times.length; i++) {
      if (Math.abs(times[i] - ms) < Math.abs(times[best] - ms)) best = i;
    }
    setHover(best);
  }

  const plottedSet = new Set(data.series.map((ser) => ser.channel));
  const hoverX = hover != null && times[hover] != null ? X(times[hover]) : null;

  return (
    <div ref={wrapRef} className="relative">
      <svg width={width} height={HEIGHT} role="img" aria-label="Telemetry with detected events shaded">
        {/* event shading */}
        {data.events.map((ev) => {
          const a = Math.max(x0, parseTs(ev.start_ts));
          const b = Math.min(x1, Math.max(parseTs(ev.end_ts), a + 60_000));
          if (b <= x0 || a >= x1) return null;
          const look = SEVERITY_STYLE[ev.severity];
          const focused = ev.id === focusEventId;
          // Events on channels that are not plotted are drawn faintly: nothing moves for them here.
          const onPlotted = ev.channels.some((c) => plottedSet.has(c));
          const w = Math.max(3, X(b) - X(a));
          return (
            <g key={ev.id} className="cursor-pointer" onClick={() => onSelectEvent(ev.id)}>
              <title>{`Event #${ev.id} · ${look.label} · ${fmtTime(parseTs(ev.start_ts))}–${fmtTime(parseTs(ev.end_ts))}${onPlotted ? "" : " · on channels not plotted"}`}</title>
              <rect x={X(a)} y={M.top} width={w} height={innerH} fill={look.shade} opacity={focused ? 0.3 : onPlotted ? 0.16 : 0.05} />
              <rect x={X(a)} y={M.top - 6} width={w} height={5} rx={1.5} fill={look.shade} opacity={focused || onPlotted ? 1 : 0.35} />
            </g>
          );
        })}

        {/* grid + axes */}
        {yTicks.map((v) => (
          <g key={`y${v}`}>
            <line x1={M.left} x2={width - M.right} y1={Y(v)} y2={Y(v)} stroke={v === 0 ? "#94a3b8" : "#e2e8f0"} strokeDasharray={v === 0 ? "4 3" : undefined} />
            <text x={M.left - 6} y={Y(v) + 4} textAnchor="end" fontSize="11" fill="#64748b">
              {v > 0 ? `+${v}` : v}
            </text>
          </g>
        ))}
        {xTicks.map((t) => {
          const d = new Date(t);
          const midnight = d.getUTCHours() === 0 && d.getUTCMinutes() === 0;
          return (
            <g key={`x${t}`}>
              <line x1={X(t)} x2={X(t)} y1={M.top} y2={HEIGHT - M.bottom} stroke={midnight ? "#cbd5e1" : "#f1f5f9"} />
              <text x={X(t)} y={HEIGHT - M.bottom + 16} textAnchor="middle" fontSize="11" fill={midnight ? "#334155" : "#64748b"} fontWeight={midnight ? 600 : 400}>
                {midnight ? fmtDate(t).replace(/ \d{4}$/, "") : fmtTime(t)}
              </text>
            </g>
          );
        })}

        {/* single channel: show the 5-minute min–max band */}
        {visible.length === 1 && (
          <path
            d={(() => {
              const s = visible[0];
              const up = s.max.map((v, i) => (v == null ? null : [X(times[i]), Y(Math.min(y1, v))] as const)).filter(Boolean) as (readonly [number, number])[];
              const dn = s.min.map((v, i) => (v == null ? null : [X(times[i]), Y(Math.max(y0, v))] as const)).filter(Boolean) as (readonly [number, number])[];
              if (up.length < 2) return "";
              return `M${up.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join("L")}L${dn.reverse().map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join("L")}Z`;
            })()}
            fill={colours[visible[0].channel]}
            opacity={0.12}
          />
        )}

        {visible.map((s) => (
          <path key={s.channel} d={path(s.mean)} fill="none" stroke={colours[s.channel]} strokeWidth={1.6} strokeLinejoin="round" />
        ))}

        {hoverX != null && <line x1={hoverX} x2={hoverX} y1={M.top} y2={HEIGHT - M.bottom} stroke="#334155" strokeWidth={1} />}

        <rect
          x={M.left}
          y={M.top}
          width={innerW}
          height={innerH}
          fill="transparent"
          onMouseMove={onMove}
          onMouseLeave={() => setHover(null)}
          style={{ pointerEvents: data.timestamps.length ? "all" : "none" }}
        />
      </svg>

      {times.length === 0 && (
        <p className="pointer-events-none absolute inset-0 flex items-center justify-center text-sm text-[var(--color-ink-muted)]">
          {emptyText}
        </p>
      )}

      {hover != null && hoverX != null && (
        <div
          className="pointer-events-none absolute top-2 z-10 rounded-lg border border-[var(--color-line)] bg-white/95 px-3 py-2 text-xs shadow-md"
          style={hoverX > width / 2 ? { right: width - hoverX + 10 } : { left: hoverX + 10 }}
        >
          <p className="mb-1 font-semibold text-[var(--color-ink)]">
            {fmtDate(times[hover])} · {fmtTime(times[hover])}
          </p>
          {visible.map((s) => (
            <p key={s.channel} className="flex items-center gap-2 text-[var(--color-ink-muted)]">
              <span className="h-2 w-2 rounded-full" style={{ background: colours[s.channel] }} />
              {channelLabel(s.channel)}
              <span className="ml-auto pl-3 font-mono text-[var(--color-ink)]">
                {s.mean[hover] == null ? "—" : `${(s.mean[hover] as number).toFixed(2)}σ`}
              </span>
            </p>
          ))}
        </div>
      )}
    </div>
  );
}
