/**
 * Live monitor screen:
 *   subsystem tiles · telemetry plot (+ event detail) | live anomaly list
 *
 * The plot follows the latest event by default; picking a tile or a channel
 * switches to manual, and "Follow latest event" switches back.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import AnomalyList, { type RightPanel } from "./AnomalyList";
import EventDetail from "./EventDetail";
import SubsystemTiles from "./SubsystemTiles";
import TelemetryChart from "./TelemetryChart";
import { fetchChannels, fetchEvent, fetchTelemetry } from "./api";
import { LINE_COLOURS, SEVERITY_STYLE, channelLabel, fmtDateTime, parseTs, subsystemLabel } from "./format";
import type {
  MonitorEvent,
  MonitorStatus,
  SubsystemChannels,
  SubsystemTile,
  TelemetryResponse,
} from "./types";

const MAX_LINES = 6;
const LIVE_HOURS = 24;
const DEFAULT_SUBSYSTEM = "subsystem_5"; // the ESA-ADB lightweight subset (channels 41–46)

function toApiTs(ms: number): string {
  return new Date(ms).toISOString().slice(0, 19);
}

export default function MonitorView({
  status,
  health,
  events,
  freshIds,
  openRequest,
}: {
  status: MonitorStatus | null;
  health: SubsystemTile[];
  events: MonitorEvent[];
  freshIds: Set<number>;
  /** Set by alerts: open this event, or the digests tab. `n` changes on every request. */
  openRequest: { n: number; eventId?: number; digests?: boolean } | null;
}) {
  const [groups, setGroups] = useState<SubsystemChannels[]>([]);
  const [subsystem, setSubsystem] = useState<string | null>(null);
  const [plotted, setPlotted] = useState<string[]>([]);
  const [follow, setFollow] = useState(true);
  const [focus, setFocus] = useState<MonitorEvent | null>(null);
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null);
  const lastFetch = useRef(0);
  const [panel, setPanel] = useState<RightPanel>("events");

  useEffect(() => {
    fetchChannels().then(setGroups).catch(() => undefined);
  }, []);

  const channelsOf = useMemo(
    () => Object.fromEntries(groups.map((g) => [g.subsystem, g.channels])) as Record<string, string[]>,
    [groups],
  );

  // Stable colour per channel while it stays plotted.
  const colours = useMemo(() => {
    const map: Record<string, string> = {};
    plotted.forEach((ch, i) => {
      map[ch] = LINE_COLOURS[i % LINE_COLOURS.length];
    });
    return map;
  }, [plotted]);

  // Follow mode: plot the latest event's channels, else the default subsystem.
  const latest = events[0];
  const latestKey = latest ? `${latest.id}:${latest.channels.join(",")}` : "";
  useEffect(() => {
    if (!follow || focus || groups.length === 0) return;
    if (latest) {
      setSubsystem(latest.subsystems[0] ?? null);
      setPlotted(latest.channels.slice(0, MAX_LINES));
    } else {
      const sub = channelsOf[DEFAULT_SUBSYSTEM] ? DEFAULT_SUBSYSTEM : groups[0].subsystem;
      setSubsystem(sub);
      setPlotted((channelsOf[sub] ?? []).slice(0, MAX_LINES));
    }
    setHidden(new Set());
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [follow, focus, groups.length, latestKey]);

  // Telemetry: live window refreshes as mission time moves; event view loads once.
  const missionTime = status?.mission_time ?? null;
  const plottedKey = plotted.join(",");
  useEffect(() => {
    if (plotted.length === 0) return;
    let cancelled = false;
    if (focus) {
      const a = parseTs(focus.start_ts);
      const b = parseTs(focus.end_ts);
      const pad = Math.max(3 * 3600_000, (b - a) * 0.6);
      fetchTelemetry({ channels: plotted, start: toApiTs(a - pad), end: toApiTs(b + pad) })
        .then((d) => !cancelled && setTelemetry(d))
        .catch(() => undefined);
      return () => {
        cancelled = true;
      };
    }
    const now = Date.now();
    const wait = Math.max(0, 1500 - (now - lastFetch.current));
    const timer = window.setTimeout(() => {
      lastFetch.current = Date.now();
      fetchTelemetry({ channels: plotted, hours: LIVE_HOURS })
        .then((d) => !cancelled && setTelemetry(d))
        .catch(() => undefined);
    }, wait);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [plottedKey, focus?.id, focus ? null : missionTime]);

  async function openEvent(id: number) {
    try {
      const ev = await fetchEvent(id);
      setFocus(ev);
      setFollow(false);
      setSubsystem(ev.subsystems[0] ?? null);
      setPlotted(ev.channels.slice(0, MAX_LINES));
      setHidden(new Set());
    } catch {
      // event removed by a jump — ignore
    }
  }

  useEffect(() => {
    if (!openRequest) return;
    if (openRequest.digests) setPanel("digests");
    if (openRequest.eventId != null) {
      setPanel("events");
      void openEvent(openRequest.eventId);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [openRequest?.n]);

  function backToLive() {
    setFocus(null);
    setFollow(true);
  }

  function pickSubsystem(sub: string) {
    setFocus(null);
    setFollow(false);
    setSubsystem(sub);
    setPlotted((channelsOf[sub] ?? []).slice(0, MAX_LINES));
    setHidden(new Set());
  }

  function toggleChannel(ch: string) {
    setFollow(false);
    setPlotted((prev) => {
      if (prev.includes(ch)) return prev.length > 1 ? prev.filter((c) => c !== ch) : prev;
      return prev.length >= MAX_LINES ? [...prev.slice(1), ch] : [...prev, ch];
    });
  }

  // Keep the open event fresh while it is still growing.
  const focusUpdate = focus ? events.find((e) => e.id === focus.id) : undefined;
  useEffect(() => {
    if (focus && focusUpdate && focusUpdate.end_ts !== focus.end_ts) {
      fetchEvent(focus.id).then(setFocus).catch(() => undefined);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focusUpdate?.end_ts]);

  const pickerChannels = subsystem ? channelsOf[subsystem] ?? [] : [];
  // Subtitle names what is plotted: the event's subsystems when showing an event.
  const shownEvent = focus ?? (follow ? latest : undefined);
  const plotSubsystems = shownEvent ? shownEvent.subsystems : subsystem ? [subsystem] : [];
  const plotWhat = shownEvent
    ? `Event #${shownEvent.id} channels · ${plotSubsystems.map(subsystemLabel).join(", ")}`
    : plotSubsystems.map(subsystemLabel).join(", ");
  const chartTitle = focus
    ? `Event #${focus.id} with 3 hours either side`
    : `Last ${LIVE_HOURS} hours of mission time`;
  const emptyText =
    status && ["indexing", "loading_model"].includes(status.phase)
      ? "Starting the monitor…"
      : "No telemetry stored for this period yet.";

  return (
    <div className="mx-auto grid h-full max-w-[1500px] min-h-0 grid-cols-1 gap-4 px-4 py-4 lg:grid-cols-[minmax(0,1fr)_380px] sm:px-6">
      <div className="flex min-h-0 flex-col gap-4 overflow-y-auto pb-2">
        <SubsystemTiles tiles={health} selected={subsystem} onSelect={pickSubsystem} />

        <section className="rounded-2xl border border-[var(--color-line)] bg-white px-4 pb-3 pt-4 shadow-sm">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-[var(--color-ink)]">{chartTitle}</h2>
              <p className="text-xs text-[var(--color-ink-muted)]">
                {plotWhat ? `${plotWhat} · ` : ""}
                Values in standard deviations from each channel's normal level (0 = normal). Shaded bands are detected
                anomalies — click one to open it.
              </p>
            </div>
            {!focus && (
              <button
                type="button"
                onClick={() => setFollow(true)}
                disabled={follow}
                className="rounded-lg border border-[var(--color-line)] px-2.5 py-1 text-xs font-medium text-[var(--color-ink)] hover:border-[var(--color-accent)] disabled:border-transparent disabled:bg-teal-50 disabled:text-[var(--color-accent-dark)]"
              >
                {follow ? "Following latest event" : "Follow latest event"}
              </button>
            )}
          </div>

          <div className="mt-2">
            <TelemetryChart
              data={telemetry}
              colours={colours}
              hidden={hidden}
              focusEventId={focus?.id ?? null}
              onSelectEvent={(id) => void openEvent(id)}
              emptyText={emptyText}
            />
          </div>

          {/* legend: plotted channels (click to hide/show) + shading key */}
          <div className="mt-1 flex flex-wrap items-center gap-1.5">
            {plotted.map((ch) => (
              <button
                key={ch}
                type="button"
                onClick={() =>
                  setHidden((prev) => {
                    const next = new Set(prev);
                    if (next.has(ch)) next.delete(ch);
                    else next.add(ch);
                    return next;
                  })
                }
                className={`inline-flex items-center gap-1.5 rounded-full border border-[var(--color-line)] px-2.5 py-0.5 text-xs ${
                  hidden.has(ch) ? "text-[var(--color-ink-muted)] line-through" : "text-[var(--color-ink)]"
                }`}
              >
                <span className="h-2 w-2 rounded-full" style={{ background: colours[ch] }} />
                {channelLabel(ch)}
              </button>
            ))}
            <span className="ml-auto flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-[var(--color-ink-muted)]">
              <span>Shading:</span>
              {(["low", "medium", "high"] as const).map((sev) => (
                <span key={sev} className="inline-flex items-center gap-1">
                  <span className="h-2.5 w-3.5 rounded-sm" style={{ background: SEVERITY_STYLE[sev].shade, opacity: 0.5 }} />
                  {SEVERITY_STYLE[sev].label}
                </span>
              ))}
              <span>· faint = event on channels not plotted</span>
            </span>
          </div>

          {!focus && pickerChannels.length > 0 && (
            <details className="mt-3 border-t border-[var(--color-line)]/70 pt-2">
              <summary className="cursor-pointer text-xs font-medium text-[var(--color-ink-muted)]">
                Choose channels from {subsystem ? subsystemLabel(subsystem) : "this subsystem"} (up to {MAX_LINES})
              </summary>
              <div className="mt-2 flex max-h-28 flex-wrap gap-1.5 overflow-y-auto">
                {pickerChannels.map((ch) => {
                  const on = plotted.includes(ch);
                  return (
                    <button
                      key={ch}
                      type="button"
                      onClick={() => toggleChannel(ch)}
                      className={`rounded-full border px-2 py-0.5 text-xs ${
                        on ? "border-transparent bg-[var(--color-ink)] text-white" : "border-[var(--color-line)] text-[var(--color-ink)] hover:border-[var(--color-accent)]"
                      }`}
                    >
                      {channelLabel(ch)}
                    </button>
                  );
                })}
              </div>
            </details>
          )}
        </section>

        {focus && (
          <EventDetail
            event={focus}
            plotted={plotted}
            colours={colours}
            onToggleChannel={toggleChannel}
            onClose={backToLive}
          />
        )}

        {!focus && status?.current_event && (
          <button
            type="button"
            onClick={() => void openEvent(status.current_event!.id)}
            className="rounded-2xl border border-red-200 bg-red-50 px-5 py-3 text-left text-sm text-red-900 shadow-sm hover:border-red-300"
          >
            <span className="font-semibold">Now: </span>
            {status.current_event.summary}{" "}
            <span className="text-red-700">
              (since {fmtDateTime(parseTs(status.current_event.start_ts))} — open)
            </span>
          </button>
        )}
      </div>

      <div className="flex min-h-[420px] flex-col lg:min-h-0">
        <AnomalyList
          events={events}
          total={status?.events_total ?? null}
          freshIds={freshIds}
          selectedId={focus?.id ?? null}
          onSelect={(id) => void openEvent(id)}
          panel={panel}
          onPanel={setPanel}
          latestDigestDay={status?.latest_digest?.day ?? null}
        />
      </div>
    </div>
  );
}
