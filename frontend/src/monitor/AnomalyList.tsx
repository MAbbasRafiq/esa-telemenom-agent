/**
 * Right-hand panel: the live list of detected events (newest first) and,
 * on its second tab, the daily digests.
 */
import { useState } from "react";
import DigestList from "./DigestList";
import { SEVERITY_STYLE, fmtDate, fmtDuration, fmtTime, parseTs, subsystemLabel } from "./format";
import type { MonitorEvent } from "./types";

type Filter = "all" | "serious";
export type RightPanel = "events" | "digests";

export default function AnomalyList({
  events,
  total,
  freshIds,
  selectedId,
  onSelect,
  panel,
  onPanel,
  latestDigestDay,
}: {
  events: MonitorEvent[];
  total: number | null;
  freshIds: Set<number>;
  selectedId: number | null;
  onSelect: (id: number) => void;
  panel: RightPanel;
  onPanel: (p: RightPanel) => void;
  latestDigestDay: string | null;
}) {
  const [filter, setFilter] = useState<Filter>("all");
  const shown = filter === "all" ? events : events.filter((e) => e.severity !== "low");

  return (
    <section className="flex min-h-0 flex-1 flex-col rounded-2xl border border-[var(--color-line)] bg-white shadow-sm">
      <header className="flex items-center justify-between gap-2 border-b border-[var(--color-line)] px-4 py-3">
        <div>
          <div className="flex gap-3" role="tablist">
            {(
              [
                ["events", "Detected anomalies"],
                ["digests", "Daily digests"],
              ] as const
            ).map(([value, label]) => (
              <button
                key={value}
                type="button"
                role="tab"
                aria-selected={panel === value}
                onClick={() => onPanel(value)}
                className={`border-b-2 pb-0.5 text-sm font-semibold ${
                  panel === value
                    ? "border-[var(--color-accent)] text-[var(--color-ink)]"
                    : "border-transparent text-[var(--color-ink-muted)] hover:text-[var(--color-ink)]"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
          <p className="text-xs text-[var(--color-ink-muted)]">
            {panel === "events"
              ? `${total == null ? "—" : `${total} in total`} · newest first`
              : "One per mission day, written after mission midnight"}
          </p>
        </div>
        <div className={`flex rounded-lg border border-[var(--color-line)] p-0.5 text-xs ${panel === "events" ? "" : "hidden"}`}>
          {(
            [
              ["all", "All"],
              ["serious", "Medium & high"],
            ] as const
          ).map(([value, label]) => (
            <button
              key={value}
              type="button"
              onClick={() => setFilter(value)}
              className={`rounded-md px-2 py-1 font-medium ${
                filter === value ? "bg-[var(--color-ink)] text-white" : "text-[var(--color-ink-muted)] hover:text-[var(--color-ink)]"
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </header>

      {panel === "digests" && <DigestList latestDay={latestDigestDay} />}
      <ol className={`min-h-0 flex-1 divide-y divide-[var(--color-line)]/70 overflow-y-auto ${panel === "events" ? "" : "hidden"}`}>
        {shown.length === 0 && (
          <li className="px-4 py-10 text-center text-sm text-[var(--color-ink-muted)]">
            {events.length === 0 ? "No anomalies detected yet." : "No medium or high anomalies in this list."}
          </li>
        )}
        {shown.map((ev) => {
          const look = SEVERITY_STYLE[ev.severity];
          const start = parseTs(ev.start_ts);
          const ongoing = ev.status === "ongoing";
          return (
            <li key={ev.id} className={freshIds.has(ev.id) ? "monitor-fresh" : ""}>
              <button
                type="button"
                onClick={() => onSelect(ev.id)}
                className={`flex w-full gap-3 px-4 py-3 text-left transition hover:bg-[var(--color-surface)] ${
                  selectedId === ev.id ? "bg-teal-50/70" : ""
                }`}
              >
                <span className={`mt-0.5 w-1 shrink-0 self-stretch rounded-full ${look.bar}`} aria-hidden="true" />
                <span className="min-w-0 flex-1">
                  <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
                    <span className="text-sm font-semibold text-[var(--color-ink)]">
                      {fmtDate(start)} · {fmtTime(start)}
                    </span>
                    <span className={`rounded-full border px-1.5 py-px text-[10px] font-semibold uppercase tracking-wide ${look.chip}`}>
                      {look.label}
                    </span>
                    {ongoing && (
                      <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-red-700">
                        <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-red-600" />
                        Ongoing
                      </span>
                    )}
                  </span>
                  <span className="mt-0.5 block text-xs text-[var(--color-ink-muted)]">
                    {ongoing ? "so far " : ""}
                    {fmtDuration(ev.duration_s)} · {ev.n_channels} channel{ev.n_channels === 1 ? "" : "s"} ·{" "}
                    {ev.subsystems.map(subsystemLabel).join(", ")}
                  </span>
                  <span className="mt-1 block text-[13px] leading-snug text-[var(--color-ink)]">{ev.summary}</span>
                </span>
              </button>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
