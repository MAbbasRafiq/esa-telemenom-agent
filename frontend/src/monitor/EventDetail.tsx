/**
 * Detail card for one event, shown under the plot when an event is opened.
 */
import { SEVERITY_STYLE, channelLabel, fmtDateTime, fmtDuration, parseTs, subsystemLabel } from "./format";
import type { MonitorEvent } from "./types";

export default function EventDetail({
  event,
  plotted,
  colours,
  onToggleChannel,
  onClose,
}: {
  event: MonitorEvent;
  plotted: string[];
  colours: Record<string, string>;
  onToggleChannel: (channel: string) => void;
  onClose: () => void;
}) {
  const look = SEVERITY_STYLE[event.severity];
  const peaks = new Map<string, number>();
  for (const s of event.segments ?? []) {
    peaks.set(s.channel, Math.max(peaks.get(s.channel) ?? 0, s.peak_score));
  }
  return (
    <section className="rounded-2xl border border-[var(--color-line)] bg-white px-5 py-4 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="flex flex-wrap items-center gap-2">
            <span className="text-base font-semibold text-[var(--color-ink)]">Event #{event.id}</span>
            <span className={`rounded-full border px-2 py-0.5 text-[11px] font-semibold uppercase tracking-wide ${look.chip}`}>
              {look.label} severity
            </span>
            <span className="text-xs font-medium text-[var(--color-ink-muted)]">
              {event.status === "ongoing" ? "Ongoing" : "Closed"}
            </span>
          </p>
          <p className="mt-1 text-sm text-[var(--color-ink-muted)]">
            {fmtDateTime(parseTs(event.start_ts))} → {fmtDateTime(parseTs(event.end_ts))} ·{" "}
            {fmtDuration(event.duration_s)}
          </p>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="rounded-lg border border-[var(--color-line)] px-3 py-1.5 text-sm font-medium text-[var(--color-ink)] hover:border-[var(--color-accent)]"
        >
          ← Back to live view
        </button>
      </div>

      <p className="mt-3 text-[15px] leading-relaxed text-[var(--color-ink)]">{event.summary}</p>

      <div className="mt-4">
        <p className="text-[11px] font-semibold uppercase tracking-[0.12em] text-[var(--color-ink-muted)]">
          Channels involved · {event.subsystems.map(subsystemLabel).join(", ")}
        </p>
        <div className="mt-2 flex flex-wrap gap-1.5">
          {event.channels.map((ch) => {
            const on = plotted.includes(ch);
            return (
              <button
                key={ch}
                type="button"
                onClick={() => onToggleChannel(ch)}
                title={peaks.has(ch) ? `Peak deviation score ${peaks.get(ch)!.toFixed(1)}` : undefined}
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium transition ${
                  on ? "border-transparent bg-[var(--color-ink)] text-white" : "border-[var(--color-line)] text-[var(--color-ink)] hover:border-[var(--color-accent)]"
                }`}
              >
                {on && <span className="h-2 w-2 rounded-full" style={{ background: colours[ch] }} />}
                {channelLabel(ch)}
              </button>
            );
          })}
        </div>
        <p className="mt-2 text-xs text-[var(--color-ink-muted)]">Click a channel to add or remove it from the plot (up to six).</p>
      </div>
    </section>
  );
}
