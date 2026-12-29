/**
 * Display helpers. Mission timestamps have no time zone, so they are parsed
 * and shown as-is (treated as UTC) — the browser's zone never shifts them.
 */
import type { Severity, TileState } from "./types";

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** "2009-03-14 14:32:00" or "2009-03-14T14:32:00" → epoch ms (as UTC). */
export function parseTs(ts: string): number {
  const m = ts.match(/^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})(?::(\d{2}))?/);
  if (!m) return Number.NaN;
  return Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], m[6] ? +m[6] : 0);
}

const pad = (n: number) => String(n).padStart(2, "0");

export function fmtTime(ms: number): string {
  const d = new Date(ms);
  return `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
}

export function fmtDate(ms: number): string {
  const d = new Date(ms);
  return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
}

export function fmtDateTime(ms: number): string {
  return `${fmtDate(ms)}, ${fmtTime(ms)}`;
}

/** Value for <input type="datetime-local"> from epoch ms (UTC fields). */
export function toInputValue(ms: number): string {
  const d = new Date(ms);
  return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}T${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}`;
}

export function fmtDuration(seconds: number): string {
  const minutes = Math.round(seconds / 60);
  if (minutes < 1) return "under a minute";
  if (minutes < 60) return `${minutes} min`;
  const h = Math.floor(minutes / 60);
  const m = minutes % 60;
  return m ? `${h} h ${m} min` : `${h} h`;
}

export function subsystemLabel(name: string): string {
  return name.replace("subsystem_", "Subsystem ");
}

export function channelLabel(name: string): string {
  return name.replace("channel_", "Ch ");
}

export const SEVERITY_STYLE: Record<Severity, { label: string; chip: string; bar: string; shade: string }> = {
  high: { label: "High", chip: "bg-red-100 text-red-800 border-red-200", bar: "bg-red-500", shade: "#ef4444" },
  medium: { label: "Medium", chip: "bg-amber-100 text-amber-900 border-amber-200", bar: "bg-amber-500", shade: "#f59e0b" },
  low: { label: "Low", chip: "bg-slate-100 text-slate-700 border-slate-200", bar: "bg-slate-400", shade: "#94a3b8" },
};

export const TILE_STYLE: Record<TileState, { dot: string; ring: string; word: string }> = {
  green: { dot: "bg-emerald-500", ring: "border-emerald-200", word: "Normal" },
  amber: { dot: "bg-amber-500", ring: "border-amber-300", word: "Watch" },
  red: { dot: "bg-red-500", ring: "border-red-300", word: "Anomaly" },
};

/** Line colours for up to six plotted channels (distinct, readable on white). */
export const LINE_COLOURS = ["#0d9488", "#4f46e5", "#d97706", "#e11d48", "#0284c7", "#475569"];
