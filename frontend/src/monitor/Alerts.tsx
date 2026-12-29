/**
 * In-app alerts: a notification (and optionally a sound) when an event opens
 * or grows to a higher severity, and when a daily digest is written.
 *
 * Settings live in the browser (localStorage) — they are a per-viewer
 * convenience; nothing about alerting is stored on the server.
 */
import { useEffect, useRef, useState } from "react";
import { SEVERITY_STYLE, fmtDateTime, parseTs } from "./format";
import type { DailyDigest, MonitorEvent, MonitorStatus, Severity } from "./types";

export type AlertLevel = "off" | "serious" | "all";
export type AlertSettings = { level: AlertLevel; sound: boolean };

const RANK: Record<Severity, number> = { low: 1, medium: 2, high: 3 };
const MIN_RANK: Record<AlertLevel, number> = { off: 99, serious: 2, all: 1 };
const STORAGE_KEY = "esa-monitor-alerts";
const MAX_TOASTS = 4;
const SOUND_GAP_MS = 2500;

function loadSettings(): AlertSettings {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const s = JSON.parse(raw) as Partial<AlertSettings>;
      if (s.level === "off" || s.level === "serious" || s.level === "all") {
        return { level: s.level, sound: s.sound !== false };
      }
    }
  } catch {
    // storage blocked — defaults
  }
  return { level: "serious", sound: true };
}

export function useAlertSettings(): [AlertSettings, (s: AlertSettings) => void] {
  const [settings, setSettings] = useState<AlertSettings>(loadSettings);
  const update = (s: AlertSettings) => {
    setSettings(s);
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(s));
    } catch {
      // ignore
    }
  };
  return [settings, update];
}

let audioCtx: AudioContext | null = null;

/** Short two-tone chime; three tones for high severity. */
export function playChime(severity: Severity | "digest") {
  try {
    audioCtx = audioCtx ?? new AudioContext();
    const ctx = audioCtx;
    if (ctx.state === "suspended") void ctx.resume();
    const tones =
      severity === "high" ? [880, 660, 880] : severity === "digest" ? [523] : severity === "medium" ? [740, 554] : [600];
    tones.forEach((freq, i) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      const t = ctx.currentTime + i * 0.18;
      osc.frequency.value = freq;
      osc.type = "sine";
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.exponentialRampToValueAtTime(0.18, t + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.16);
      osc.connect(gain).connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 0.17);
    });
  } catch {
    // audio unavailable (browser policy before any click) — the toast still shows
  }
}

type Toast =
  | { key: string; kind: "event"; event: MonitorEvent; escalated: boolean }
  | { key: string; kind: "digest"; digest: DailyDigest };

export function AlertSettingsControl({
  settings,
  onChange,
}: {
  settings: AlertSettings;
  onChange: (s: AlertSettings) => void;
}) {
  return (
    <div className="flex items-center gap-1.5 text-xs text-[var(--color-ink-muted)]">
      <label className="flex items-center gap-1.5">
        <span aria-hidden>🔔</span>
        <span className="sr-only sm:not-sr-only">Alerts</span>
        <select
          value={settings.level}
          onChange={(e) => onChange({ ...settings, level: e.target.value as AlertLevel })}
          className="rounded-lg border border-[var(--color-line)] bg-white px-2 py-1 text-xs text-[var(--color-ink)]"
        >
          <option value="serious">Medium &amp; high</option>
          <option value="all">All events</option>
          <option value="off">Off</option>
        </select>
      </label>
      <button
        type="button"
        onClick={() => {
          const next = { ...settings, sound: !settings.sound };
          onChange(next);
          if (next.sound) playChime("medium"); // also unlocks audio after this click
        }}
        disabled={settings.level === "off"}
        className="rounded-lg border border-[var(--color-line)] bg-white px-2 py-1 text-xs text-[var(--color-ink)] disabled:opacity-40"
        aria-pressed={settings.sound}
      >
        {settings.sound ? "Sound on" : "Sound off"}
      </button>
    </div>
  );
}

export function AlertToasts({
  batch,
  status,
  settings,
  onOpenEvent,
  onOpenDigests,
}: {
  batch: { n: number; events: MonitorEvent[] };
  status: MonitorStatus | null;
  settings: AlertSettings;
  onOpenEvent: (id: number) => void;
  onOpenDigests: () => void;
}) {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const alerted = useRef<Map<number, number>>(new Map());
  const lastSound = useRef(0);
  const lastDigest = useRef<string | null | undefined>(undefined);

  function push(t: Toast, sound: Severity | "digest") {
    setToasts((prev) => [t, ...prev.filter((x) => x.key !== t.key)].slice(0, MAX_TOASTS));
    const ttl = t.kind === "event" && t.event.severity === "high" ? 30000 : 12000;
    window.setTimeout(() => setToasts((prev) => prev.filter((x) => x.key !== t.key)), ttl);
    const now = Date.now();
    if (settings.sound && now - lastSound.current > SOUND_GAP_MS) {
      lastSound.current = now;
      playChime(sound);
    }
  }

  // Events: new ones, and ones that grew to a higher severity.
  useEffect(() => {
    if (batch.n === 0 || settings.level === "off") return;
    const min = MIN_RANK[settings.level];
    const due = batch.events
      .filter((e) => RANK[e.severity] >= min && RANK[e.severity] > (alerted.current.get(e.id) ?? 0))
      .sort((a, b) => RANK[b.severity] - RANK[a.severity]);
    due.forEach((e) => {
      const escalated = alerted.current.has(e.id);
      alerted.current.set(e.id, RANK[e.severity]);
      push({ key: `e${e.id}`, kind: "event", event: e, escalated }, e.severity);
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [batch.n]);

  // Digest: the first status only sets the baseline.
  const digest = status?.latest_digest ?? null;
  useEffect(() => {
    if (!status) return;
    const day = digest?.day ?? null;
    if (lastDigest.current === undefined) {
      lastDigest.current = day;
      return;
    }
    if (day && day !== lastDigest.current && (lastDigest.current === null || day > lastDigest.current)) {
      if (settings.level !== "off" && digest) push({ key: `d${day}`, kind: "digest", digest }, "digest");
    }
    lastDigest.current = day;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [digest?.day, status != null]);

  if (toasts.length === 0) return null;
  return (
    <div className="pointer-events-none fixed right-4 top-4 z-50 flex w-[min(380px,calc(100vw-2rem))] flex-col gap-2" aria-live="polite">
      {toasts.map((t) => {
        const close = () => setToasts((prev) => prev.filter((x) => x.key !== t.key));
        if (t.kind === "digest") {
          return (
            <div key={t.key} className="pointer-events-auto rounded-xl border border-teal-200 bg-white px-4 py-3 text-sm shadow-lg">
              <div className="flex items-start justify-between gap-2">
                <button type="button" className="text-left" onClick={() => { onOpenDigests(); close(); }}>
                  <p className="text-xs font-semibold uppercase tracking-wide text-[var(--color-accent-dark)]">Daily digest</p>
                  <p className="mt-1 text-[var(--color-ink)]">{t.digest.text}</p>
                </button>
                <button type="button" onClick={close} className="text-[var(--color-ink-muted)]" aria-label="Dismiss">×</button>
              </div>
            </div>
          );
        }
        const e = t.event;
        const look = SEVERITY_STYLE[e.severity];
        return (
          <div
            key={t.key}
            className={`pointer-events-auto rounded-xl border bg-white px-4 py-3 text-sm shadow-lg ${
              e.severity === "high" ? "border-red-300" : e.severity === "medium" ? "border-amber-300" : "border-slate-200"
            }`}
          >
            <div className="flex items-start justify-between gap-2">
              <button type="button" className="text-left" onClick={() => { onOpenEvent(e.id); close(); }}>
                <p className="flex items-center gap-2 text-xs font-semibold">
                  <span className={`rounded-full border px-1.5 py-0.5 ${look.chip}`}>{look.label}</span>
                  <span className="text-[var(--color-ink)]">
                    {t.escalated ? `Event #${e.id} became ${look.label.toLowerCase()}` : `New anomaly #${e.id}`}
                  </span>
                </p>
                <p className="mt-1 text-[var(--color-ink)]">{e.summary}</p>
                <p className="mt-0.5 text-xs text-[var(--color-ink-muted)]">
                  {fmtDateTime(parseTs(e.start_ts))} · click to open
                </p>
              </button>
              <button type="button" onClick={close} className="text-[var(--color-ink-muted)]" aria-label="Dismiss">×</button>
            </div>
          </div>
        );
      })}
    </div>
  );
}
