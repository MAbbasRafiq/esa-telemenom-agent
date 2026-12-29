/**
 * Always-visible strip: overall status, mission clock, replay controls.
 */
import { useEffect, useState } from "react";
import { sendControl } from "./api";
import { fmtDate, fmtTime, parseTs, toInputValue } from "./format";
import type { MonitorStatus } from "./types";

const SPEEDS: { value: number | null; label: string }[] = [
  { value: 1, label: "Real time" },
  { value: 60, label: "1 hour / min" },
  { value: 600, label: "10 hours / min" },
  { value: 2880, label: "1 day / 30 s" },
  { value: null, label: "Maximum" },
];

const PHASE_WORDS: Record<string, string> = {
  stopped: "Monitor stopped",
  indexing: "Preparing telemetry…",
  loading_model: "Loading model…",
  warming_up: "Warming up…",
  paused: "Paused",
  finished: "End of telemetry reached",
  error: "Monitor error",
};

function StatusPill({ status, connected }: { status: MonitorStatus | null; connected: boolean }) {
  if (!connected || !status) {
    return (
      <span className="inline-flex items-center gap-2 rounded-full border border-slate-300 bg-slate-100 px-3 py-1.5 text-sm font-semibold text-slate-600">
        <span className="h-2.5 w-2.5 rounded-full bg-slate-400" />
        Connecting…
      </span>
    );
  }
  if (status.phase !== "running") {
    const isError = status.phase === "error";
    return (
      <span
        className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-sm font-semibold ${
          isError ? "border-red-300 bg-red-50 text-red-800" : "border-slate-300 bg-slate-100 text-slate-700"
        }`}
        title={status.error ?? status.message}
      >
        <span className={`h-2.5 w-2.5 rounded-full ${isError ? "bg-red-500" : "bg-slate-400"}`} />
        {PHASE_WORDS[status.phase] ?? status.phase}
        {status.phase === "warming_up" && status.warmup_progress != null && (
          <span className="font-normal">{Math.round(status.warmup_progress * 100)}%</span>
        )}
      </span>
    );
  }
  const level = status.status_level;
  const look =
    level === "anomaly"
      ? { box: "border-red-300 bg-red-600 text-white", dot: "bg-white animate-pulse", text: "Anomaly in progress" }
      : level === "warning"
        ? { box: "border-amber-300 bg-amber-100 text-amber-900", dot: "bg-amber-500 animate-pulse", text: "Minor deviation" }
        : { box: "border-emerald-200 bg-emerald-50 text-emerald-800", dot: "bg-emerald-500", text: "All systems nominal" };
  return (
    <span className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-sm font-semibold ${look.box}`}>
      <span className={`h-2.5 w-2.5 rounded-full ${look.dot}`} />
      {look.text}
    </span>
  );
}

export default function StatusBar({
  status,
  connected,
}: {
  status: MonitorStatus | null;
  connected: boolean;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [jumpValue, setJumpValue] = useState("");
  const [jumpOpen, setJumpOpen] = useState(false);

  const missionMs = status?.mission_time ? parseTs(status.mission_time) : null;
  const dataStart = status?.data_start ? parseTs(status.data_start) : null;
  const dataEnd = dataStart != null && status?.total_rows ? dataStart + (status.total_rows - 1) * 30_000 : null;
  const paused = status?.phase === "paused";
  const live = status && ["running", "warming_up", "paused"].includes(status.phase);

  useEffect(() => {
    if (jumpOpen && !jumpValue && missionMs != null) setJumpValue(toInputValue(missionMs));
  }, [jumpOpen, jumpValue, missionMs]);

  async function run(body: Parameters<typeof sendControl>[0]) {
    setBusy(true);
    setError(null);
    try {
      await sendControl(body);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not reach the monitor.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
      <StatusPill status={status} connected={connected} />

      <div className="leading-tight">
        <p className="text-[10px] font-semibold uppercase tracking-[0.14em] text-[var(--color-ink-muted)]">
          Mission time
        </p>
        <p className="font-mono text-sm text-[var(--color-ink)]">
          {missionMs != null ? (
            <>
              {fmtDate(missionMs)} <span className="font-semibold">{fmtTime(missionMs)}</span>
            </>
          ) : (
            "—"
          )}
        </p>
      </div>

      <div className="ml-auto flex flex-wrap items-center gap-2">
        <button
          type="button"
          disabled={busy || !live}
          onClick={() => void run({ action: paused ? "resume" : "pause" })}
          className="rounded-lg border border-[var(--color-line)] bg-white px-3 py-1.5 text-sm font-medium text-[var(--color-ink)] shadow-sm transition hover:border-[var(--color-accent)] disabled:opacity-40"
        >
          {paused ? "▶ Resume" : "❚❚ Pause"}
        </button>

        <label className="flex items-center gap-1.5 text-xs text-[var(--color-ink-muted)]">
          Speed
          <select
            value={status?.speed == null ? "max" : String(status.speed)}
            disabled={busy || !status}
            onChange={(e) =>
              void run({ action: "speed", speed: e.target.value === "max" ? null : Number(e.target.value) })
            }
            className="rounded-lg border border-[var(--color-line)] bg-white px-2 py-1.5 text-sm text-[var(--color-ink)] shadow-sm"
          >
            {SPEEDS.map((s) => (
              <option key={s.label} value={s.value == null ? "max" : String(s.value)}>
                {s.label}
              </option>
            ))}
            {status?.speed != null && !SPEEDS.some((s) => s.value === status.speed) && (
              <option value={String(status.speed)}>{status.speed}× real time</option>
            )}
          </select>
        </label>

        {jumpOpen ? (
          <form
            className="flex items-center gap-1.5"
            onSubmit={(e) => {
              e.preventDefault();
              if (jumpValue) {
                void run({ action: "jump", mission_time: jumpValue.replace("T", " ") + ":00" });
                setJumpOpen(false);
              }
            }}
          >
            <input
              type="datetime-local"
              value={jumpValue}
              min={dataStart != null ? toInputValue(dataStart) : undefined}
              max={dataEnd != null ? toInputValue(dataEnd) : undefined}
              onChange={(e) => setJumpValue(e.target.value)}
              className="rounded-lg border border-[var(--color-line)] bg-white px-2 py-1 text-sm shadow-sm"
            />
            <button
              type="submit"
              disabled={busy}
              className="rounded-lg bg-[var(--color-accent)] px-3 py-1.5 text-sm font-semibold text-white hover:bg-[var(--color-accent-dark)]"
            >
              Go
            </button>
            <button
              type="button"
              onClick={() => setJumpOpen(false)}
              className="px-1 text-sm text-[var(--color-ink-muted)] hover:text-[var(--color-ink)]"
              aria-label="Cancel jump"
            >
              ×
            </button>
          </form>
        ) : (
          <button
            type="button"
            disabled={busy || !status}
            onClick={() => {
              setJumpValue("");
              setJumpOpen(true);
            }}
            className="rounded-lg border border-[var(--color-line)] bg-white px-3 py-1.5 text-sm font-medium text-[var(--color-ink)] shadow-sm transition hover:border-[var(--color-accent)] disabled:opacity-40"
            title="Continue monitoring from another date"
          >
            Jump to date
          </button>
        )}
      </div>

      {error && (
        <p className="w-full text-xs text-[var(--color-danger)]" role="alert">
          {error}
        </p>
      )}
    </div>
  );
}
