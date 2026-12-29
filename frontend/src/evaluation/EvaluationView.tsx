/**
 * Evaluation screen: what the live monitor detected, compared with ESA's
 * ground-truth labels, over the mission time it has actually watched.
 *
 * This is the only screen that shows labels. Operators work from the Live
 * monitor, which never reads them (real SUPARCO telemetry may have none).
 */
import { useCallback, useEffect, useMemo, useState } from "react";
import { SEVERITY_STYLE, channelLabel, fmtDate, fmtDateTime, fmtDuration, parseTs } from "../monitor/format";
import { fetchEvaluation } from "./api";
import type { EvalScope, EvaluationResponse, EvaluationResult, LabelStatus, LabelledAnomaly } from "./types";

const REFRESH_MS = 10_000;

const STATUS_STYLE: Record<LabelStatus, { label: string; chip: string; colour: string }> = {
  detected: { label: "Detected", chip: "border-emerald-200 bg-emerald-50 text-emerald-800", colour: "#059669" },
  missed: { label: "Missed", chip: "border-red-200 bg-red-50 text-red-800", colour: "#dc2626" },
  pending: { label: "Not decided yet", chip: "border-slate-200 bg-slate-50 text-slate-700", colour: "#94a3b8" },
};

function pct(value: number | null | undefined, digits = 1): string {
  return value == null ? "–" : `${(value * 100).toFixed(digits)}%`;
}

function fmtSpan(seconds: number): string {
  const days = seconds / 86400;
  if (days >= 2) return `${Math.round(days)} days`;
  return fmtDuration(seconds);
}

function timing(delay: number | null): string {
  if (delay == null) return "–";
  const words = fmtDuration(Math.abs(delay));
  if (Math.abs(delay) < 60) return "at the labelled start";
  return delay < 0 ? `${words} before` : `${words} after`;
}

function Kpi({ label, value, hint, tone }: { label: string; value: string; hint?: string; tone?: "good" | "bad" }) {
  const colour = tone === "good" ? "text-emerald-700" : tone === "bad" ? "text-red-700" : "text-[var(--color-ink)]";
  return (
    <div className="rounded-2xl border border-[var(--color-line)] bg-white px-4 py-3 shadow-sm">
      <p className="text-xs font-medium text-[var(--color-ink-muted)]">{label}</p>
      <p className={`mt-1 text-2xl font-semibold tabular-nums ${colour}`}>{value}</p>
      {hint && <p className="mt-0.5 text-xs text-[var(--color-ink-muted)]">{hint}</p>}
    </div>
  );
}

function ConfusionMatrix({ r }: { r: EvaluationResult }) {
  const s = r.summary;
  const cell = "px-3 py-3 text-center tabular-nums";
  return (
    <div className="rounded-2xl border border-[var(--color-line)] bg-white p-4 shadow-sm">
      <h3 className="text-sm font-semibold text-[var(--color-ink)]">Event-wise confusion matrix</h3>
      <p className="mt-0.5 text-xs text-[var(--color-ink-muted)]">ESA-ADB rules: one labelled anomaly = one event.</p>
      <table className="mt-3 w-full text-sm">
        <thead>
          <tr className="text-xs text-[var(--color-ink-muted)]">
            <th />
            <th className="px-3 pb-1 font-medium">Monitor alarmed</th>
            <th className="px-3 pb-1 font-medium">No alarm</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th className="pr-2 text-left text-xs font-medium text-[var(--color-ink-muted)]">Labelled anomaly</th>
            <td className={`${cell} rounded-tl-lg bg-emerald-50 text-emerald-900`}>
              <span className="text-lg font-semibold">{s.detected}</span>
              <span className="block text-[11px]">TP · detected</span>
            </td>
            <td className={`${cell} rounded-tr-lg bg-red-50 text-red-900`}>
              <span className="text-lg font-semibold">{s.missed}</span>
              <span className="block text-[11px]">FN · missed</span>
            </td>
          </tr>
          <tr>
            <th className="pr-2 text-left text-xs font-medium text-[var(--color-ink-muted)]">No label</th>
            <td className={`${cell} rounded-bl-lg bg-amber-50 text-amber-900`}>
              <span className="text-lg font-semibold">{s.false_alarms}</span>
              <span className="block text-[11px]">FP · false alarms</span>
            </td>
            <td className={`${cell} rounded-br-lg bg-slate-50 text-slate-500`}>
              <span className="text-lg font-semibold">n/a</span>
              <span className="block text-[11px]">TN · not used</span>
            </td>
          </tr>
        </tbody>
      </table>
      {s.pending > 0 && (
        <p className="mt-2 text-xs text-[var(--color-ink-muted)]">
          {s.pending} labelled {s.pending === 1 ? "anomaly is" : "anomalies are"} still running or ended less than 45
          mission-minutes ago, so not counted yet.
        </p>
      )}
    </div>
  );
}

function LabReferenceCard({ r }: { r: EvaluationResult }) {
  const s = r.summary;
  const ref = r.lab_reference;
  const row = "flex items-baseline justify-between gap-3 py-1.5";
  return (
    <div className="rounded-2xl border border-[var(--color-line)] bg-white p-4 shadow-sm">
      <h3 className="text-sm font-semibold text-[var(--color-ink)]">Compared with the offline lab run</h3>
      <p className="mt-0.5 text-xs text-[var(--color-ink-muted)]">Same model, scored by TimeEval on the whole test file.</p>
      <div className="mt-3 divide-y divide-[var(--color-line)]/70 text-sm">
        <div className={`${row} text-xs text-[var(--color-ink-muted)]`}>
          <span />
          <span className="ml-auto w-28 text-right">This replay</span>
          <span className="w-28 text-right">Lab run</span>
        </div>
        <div className={row}>
          <span>Detection rate</span>
          <span className="ml-auto w-28 text-right tabular-nums">
            {pct(s.recall)} <span className="text-xs text-[var(--color-ink-muted)]">({s.detected}/{s.detected + s.missed})</span>
          </span>
          <span className="w-28 text-right tabular-nums">
            {ref ? (
              <>
                {pct(ref.recall)} <span className="text-xs text-[var(--color-ink-muted)]">({ref.detected}/{ref.labels})</span>
              </>
            ) : (
              "–"
            )}
          </span>
        </div>
        <div className={row}>
          <span>Alarming precision</span>
          <span className="ml-auto w-28 text-right tabular-nums">{pct(s.alarming_precision)}</span>
          <span className="w-28 text-right tabular-nums">{ref ? pct(ref.alarming_precision) : "–"}</span>
        </div>
        <div className={row}>
          <span>Period</span>
          <span className="ml-auto w-28 text-right text-xs">{fmtSpan(r.coverage.watched_s)} watched</span>
          <span className="w-28 text-right text-xs">2007–2013</span>
        </div>
      </div>
      <p className="mt-2 text-xs text-[var(--color-ink-muted)]">
        Alarming precision = detected / (detected + repeat alarms on the same anomaly). The lab run's EW precision (
        {ref ? pct(ref.ew_precision, 2) : "–"}) is TNR-corrected and not comparable with the alarm precision above.
      </p>
    </div>
  );
}

/** Watched period as a strip: labelled anomalies above (by outcome), false alarms below. */
function Timeline({ r, onPick }: { r: EvaluationResult; onPick: (id: string) => void }) {
  const t0 = r.coverage.first ? parseTs(r.coverage.first) : NaN;
  const t1 = r.coverage.last ? parseTs(r.coverage.last) : NaN;
  if (!Number.isFinite(t0) || !Number.isFinite(t1) || t1 <= t0) return null;
  const W = 1000;
  const x = (ms: number) => Math.max(0, Math.min(W, ((ms - t0) / (t1 - t0)) * W));
  return (
    <div className="rounded-2xl border border-[var(--color-line)] bg-white p-4 shadow-sm">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-sm font-semibold text-[var(--color-ink)]">Watched period</h3>
        <div className="flex flex-wrap gap-3 text-xs text-[var(--color-ink-muted)]">
          {(["detected", "missed", "pending"] as const).map((k) => (
            <span key={k} className="inline-flex items-center gap-1">
              <span className="h-2 w-3 rounded-sm" style={{ background: STATUS_STYLE[k].colour }} />
              {STATUS_STYLE[k].label}
            </span>
          ))}
          <span className="inline-flex items-center gap-1">
            <span className="h-3 w-px bg-amber-500" /> False alarm
          </span>
        </div>
      </div>
      <svg viewBox={`0 0 ${W} 56`} className="mt-3 h-14 w-full" preserveAspectRatio="none" role="img" aria-label="Timeline of labelled anomalies and false alarms">
        <rect x={0} y={4} width={W} height={22} rx={3} fill="#f8fafc" />
        <rect x={0} y={34} width={W} height={18} rx={3} fill="#f8fafc" />
        {r.false_alarms.map((f) => (
          <rect key={f.id} x={x(parseTs(f.start_ts))} y={36} width={1.2} height={14} fill="#f59e0b" opacity={0.7}>
            <title>False alarm · {fmtDateTime(parseTs(f.start_ts))}</title>
          </rect>
        ))}
        {r.labels.map((l) => {
          const a = x(parseTs(l.start));
          const b = x(parseTs(l.end));
          return (
            <rect
              key={l.id}
              x={a}
              y={6}
              width={Math.max(3, b - a)}
              height={18}
              rx={1.5}
              fill={STATUS_STYLE[l.status].colour}
              className="cursor-pointer"
              onClick={() => onPick(l.id)}
            >
              <title>
                {l.id} · {l.category} · {STATUS_STYLE[l.status].label} · {fmtDateTime(parseTs(l.start))}
              </title>
            </rect>
          );
        })}
      </svg>
      <div className="mt-1 flex justify-between text-[11px] text-[var(--color-ink-muted)]">
        <span>{fmtDate(t0)}</span>
        <span>{fmtDate(t1)}</span>
      </div>
    </div>
  );
}

function LabelTable({ rows, picked, onPick }: { rows: LabelledAnomaly[]; picked: string | null; onPick: (id: string) => void }) {
  const [filter, setFilter] = useState<LabelStatus | "all">("all");
  const shown = filter === "all" ? rows : rows.filter((r) => r.status === filter);
  return (
    <section className="rounded-2xl border border-[var(--color-line)] bg-white shadow-sm">
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--color-line)] px-4 py-3">
        <h3 className="text-sm font-semibold text-[var(--color-ink)]">Labelled anomalies in watched time</h3>
        <div className="flex gap-1 text-xs">
          {(["all", "detected", "missed", "pending"] as const).map((k) => (
            <button
              key={k}
              type="button"
              onClick={() => setFilter(k)}
              className={`rounded-full border px-2.5 py-0.5 ${
                filter === k ? "border-[var(--color-ink)] bg-[var(--color-ink)] text-white" : "border-[var(--color-line)] text-[var(--color-ink-muted)]"
              }`}
            >
              {k === "all" ? "All" : STATUS_STYLE[k].label}
            </button>
          ))}
        </div>
      </header>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[760px] text-left text-sm">
          <thead className="border-b border-[var(--color-line)] text-xs uppercase tracking-wide text-[var(--color-ink-muted)]">
            <tr>
              <th className="px-4 py-2 font-medium">Label</th>
              <th className="px-4 py-2 font-medium">Starts</th>
              <th className="px-4 py-2 font-medium">Length</th>
              <th className="px-4 py-2 font-medium">Channels</th>
              <th className="px-4 py-2 font-medium">Outcome</th>
              <th className="px-4 py-2 font-medium">First alarm</th>
              <th className="px-4 py-2 font-medium">Alarms</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--color-line)]/70">
            {shown.length === 0 && (
              <tr>
                <td colSpan={7} className="px-4 py-8 text-center text-[var(--color-ink-muted)]">
                  None in the watched time.
                </td>
              </tr>
            )}
            {shown.map((l) => (
              <tr
                key={l.id}
                id={`label-${l.id}`}
                onClick={() => onPick(l.id)}
                className={`cursor-pointer ${picked === l.id ? "bg-teal-50" : "hover:bg-slate-50"}`}
              >
                <td className="px-4 py-2">
                  <p className="font-medium text-[var(--color-ink)]">{l.id}</p>
                  <p className="text-xs text-[var(--color-ink-muted)]">
                    {l.category} · {l.class.replace("class_", "class ")}
                  </p>
                </td>
                <td className="px-4 py-2 text-xs">{fmtDateTime(parseTs(l.start))}</td>
                <td className="px-4 py-2 text-xs">
                  {fmtSpan(l.duration_s)}
                  {l.partly_watched && (
                    <span className="block text-[var(--color-ink-muted)]">{pct(l.watched_fraction, 0)} watched</span>
                  )}
                </td>
                <td className="px-4 py-2 text-xs" title={l.channels.join(", ")}>
                  {l.channels.slice(0, 3).map(channelLabel).join(", ")}
                  {l.channels.length > 3 && ` +${l.channels.length - 3}`}
                </td>
                <td className="px-4 py-2 text-xs">
                  <span className={`rounded-full border px-2 py-0.5 ${STATUS_STYLE[l.status].chip}`}>{STATUS_STYLE[l.status].label}</span>
                  {l.channel_match === false && <span className="block pt-1 text-[var(--color-ink-muted)]">other channels</span>}
                </td>
                <td className="px-4 py-2 text-xs">{timing(l.delay_s)}</td>
                <td className="px-4 py-2 text-xs tabular-nums">{l.event_ids.length || "–"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function FalseAlarmTable({ r }: { r: EvaluationResult }) {
  const [limit, setLimit] = useState(25);
  const rows = useMemo(() => [...r.false_alarms].reverse(), [r.false_alarms]);
  return (
    <section className="rounded-2xl border border-[var(--color-line)] bg-white shadow-sm">
      <header className="border-b border-[var(--color-line)] px-4 py-3">
        <h3 className="text-sm font-semibold text-[var(--color-ink)]">False alarms ({rows.length})</h3>
        <p className="text-xs text-[var(--color-ink-muted)]">Monitor events that overlap no labelled anomaly in this scope. Newest first.</p>
      </header>
      <ul className="divide-y divide-[var(--color-line)]/70 text-sm">
        {rows.length === 0 && <li className="px-4 py-6 text-center text-[var(--color-ink-muted)]">None.</li>}
        {rows.slice(0, limit).map((f) => (
          <li key={f.id} className="flex flex-wrap items-baseline gap-x-3 gap-y-1 px-4 py-2">
            <span className={`rounded-full border px-2 py-0.5 text-xs ${SEVERITY_STYLE[f.severity].chip}`}>
              {SEVERITY_STYLE[f.severity].label}
            </span>
            <span className="text-xs tabular-nums text-[var(--color-ink-muted)]">#{f.id}</span>
            <span className="text-xs">{fmtDateTime(parseTs(f.start_ts))}</span>
            <span className="min-w-0 flex-1 text-xs text-[var(--color-ink-muted)]">{f.summary}</span>
          </li>
        ))}
      </ul>
      {rows.length > limit && (
        <button
          type="button"
          onClick={() => setLimit((n) => n + 50)}
          className="w-full border-t border-[var(--color-line)] py-2 text-xs font-medium text-[var(--color-accent-dark)] hover:bg-slate-50"
        >
          Show more ({rows.length - limit} left)
        </button>
      )}
    </section>
  );
}

export default function EvaluationView({ active }: { active: boolean }) {
  const [scope, setScope] = useState<EvalScope>("all");
  const [data, setData] = useState<EvaluationResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [picked, setPicked] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      setData(await fetchEvaluation(scope));
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load the evaluation.");
    }
  }, [scope]);

  // Load when shown, and keep up with the replay while the screen is open.
  useEffect(() => {
    if (!active) return;
    void load();
    const t = window.setInterval(() => void load(), REFRESH_MS);
    return () => window.clearInterval(t);
  }, [active, load]);

  function pick(id: string) {
    setPicked(id);
    document.getElementById(`label-${id}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  const r = data && data.available ? data : null;
  const s = r?.summary;

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-6xl px-4 py-6 sm:px-6">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <h2 className="font-[family-name:var(--font-display)] text-2xl text-[var(--color-ink)]">Evaluation</h2>
            <p className="mt-1 max-w-2xl text-sm text-[var(--color-ink-muted)]">
              How well the monitor's detections match ESA's ground-truth labels, over the mission time it has watched so
              far. Updates as the replay runs.
            </p>
          </div>
          <div className="flex rounded-xl border border-[var(--color-line)] bg-[var(--color-surface)] p-1 text-sm" role="radiogroup" aria-label="Which labels count">
            {(
              [
                ["all", "Rare events + anomalies"],
                ["anomaly", "Anomalies only"],
              ] as const
            ).map(([value, label]) => (
              <button
                key={value}
                type="button"
                role="radio"
                aria-checked={scope === value}
                onClick={() => setScope(value)}
                className={`rounded-lg px-3 py-1.5 font-medium ${
                  scope === value ? "bg-white text-[var(--color-ink)] shadow-sm" : "text-[var(--color-ink-muted)] hover:text-[var(--color-ink)]"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <p className="mt-4 rounded-xl border border-amber-200 bg-amber-50 px-4 py-2.5 text-sm text-amber-900">
          For analysts and model evaluation. Labels appear only on this screen: the live monitor, alerts and assistant
          never use them, because real mission telemetry may not have any.
        </p>

        {error && (
          <p className="mt-4 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800" role="alert">
            {error}
          </p>
        )}

        {data && !data.available && (
          <p className="mt-4 rounded-xl border border-[var(--color-line)] bg-white px-4 py-6 text-center text-sm text-[var(--color-ink-muted)]">
            {data.reason}
          </p>
        )}

        {!data && !error && <p className="mt-6 text-sm text-[var(--color-ink-muted)]">Loading…</p>}

        {r && s && (
          <div className="mt-5 flex flex-col gap-4">
            <p className="text-xs text-[var(--color-ink-muted)]">
              {r.coverage.first && r.coverage.last ? (
                <>
                  Watched {fmtSpan(r.coverage.watched_s)} of mission time, {fmtDateTime(parseTs(r.coverage.first))} to{" "}
                  {fmtDateTime(parseTs(r.coverage.last))}
                  {r.coverage.periods > 1 && ` in ${r.coverage.periods} stretches (the replay jumped)`}. {s.outside_watched}{" "}
                  labelled {s.outside_watched === 1 ? "anomaly lies" : "anomalies lie"} outside it and {s.outside_watched === 1 ? "is" : "are"} not
                  scored. Labels: {r.labels_file}, target channels only.
                </>
              ) : (
                "The monitor has not watched any mission time yet."
              )}
            </p>

            <div className="grid grid-cols-2 gap-3 md:grid-cols-3 lg:grid-cols-6">
              <Kpi label="Labelled anomalies" value={String(s.labels)} hint={s.pending ? `${s.pending} not decided yet` : "in watched time"} />
              <Kpi label="Detected" value={String(s.detected)} tone="good" hint={`${s.channel_match} on a labelled channel`} />
              <Kpi label="Missed" value={String(s.missed)} tone={s.missed ? "bad" : undefined} />
              <Kpi label="Detection rate" value={pct(s.recall)} hint="detected ÷ (detected + missed)" />
              <Kpi label="False alarms" value={String(s.false_alarms)} hint={`of ${s.events} monitor events`} tone={s.false_alarms ? "bad" : undefined} />
              <Kpi label="Alarm precision" value={pct(s.precision)} hint="events matching a label" />
            </div>

            <div className="grid gap-4 lg:grid-cols-2">
              <ConfusionMatrix r={r} />
              <LabReferenceCard r={r} />
            </div>

            <Timeline r={r} onPick={pick} />

            <div className="grid gap-4 sm:grid-cols-3">
              <div className="rounded-2xl border border-[var(--color-line)] bg-white p-4 text-sm shadow-sm sm:col-span-1">
                <h3 className="text-sm font-semibold text-[var(--color-ink)]">By category</h3>
                <table className="mt-2 w-full text-xs">
                  <thead className="text-[var(--color-ink-muted)]">
                    <tr>
                      <th className="py-1 text-left font-medium" />
                      <th className="py-1 text-right font-medium">Labels</th>
                      <th className="py-1 text-right font-medium">Detected</th>
                      <th className="py-1 text-right font-medium">Missed</th>
                    </tr>
                  </thead>
                  <tbody>
                    {r.by_category.map((c) => (
                      <tr key={c.category}>
                        <td className="py-1">{c.category}</td>
                        <td className="py-1 text-right tabular-nums">{c.labels}</td>
                        <td className="py-1 text-right tabular-nums">{c.detected}</td>
                        <td className="py-1 text-right tabular-nums">{c.missed}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="rounded-2xl border border-[var(--color-line)] bg-white p-4 text-sm shadow-sm sm:col-span-2">
                <h3 className="text-sm font-semibold text-[var(--color-ink)]">Alarm timing</h3>
                <p className="mt-2 text-xs leading-relaxed text-[var(--color-ink-muted)]">
                  {s.median_delay_s == null ? (
                    "No detections yet."
                  ) : (
                    <>
                      Typical first alarm: <span className="font-medium text-[var(--color-ink)]">{timing(s.median_delay_s)}</span>
                      {Math.abs(s.median_delay_s) < 60 ? "" : " the labelled start"} (median). {s.early} detected {s.early === 1 ? "anomaly was" : "anomalies were"} flagged before the
                      labelled start, {s.late} at or after it. {s.redundant} repeat {s.redundant === 1 ? "alarm" : "alarms"} fell on
                      anomalies already detected; they are not false alarms but do add operator load.
                    </>
                  )}
                </p>
              </div>
            </div>

            <LabelTable rows={r.labels} picked={picked} onPick={pick} />
            <FalseAlarmTable r={r} />
          </div>
        )}
      </div>
    </div>
  );
}
