/**
 * Daily digests, newest mission day first. One is written at each mission
 * midnight; the list refreshes when a new one arrives.
 */
import { useEffect, useState } from "react";
import { fetchDigests } from "./api";
import type { DailyDigest } from "./types";

export default function DigestList({ latestDay }: { latestDay: string | null }) {
  const [digests, setDigests] = useState<DailyDigest[] | null>(null);

  useEffect(() => {
    fetchDigests(60)
      .then(setDigests)
      .catch(() => setDigests([]));
  }, [latestDay]);

  return (
    <ol className="min-h-0 flex-1 divide-y divide-[var(--color-line)]/70 overflow-y-auto">
      {digests === null && <li className="px-4 py-10 text-center text-sm text-[var(--color-ink-muted)]">Loading…</li>}
      {digests?.length === 0 && (
        <li className="px-4 py-10 text-center text-sm text-[var(--color-ink-muted)]">
          No digest yet. One is written after each mission midnight, once that day's last anomaly has ended.
        </li>
      )}
      {digests?.map((d) => (
        <li key={d.day} className="px-4 py-3">
          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            {d.high > 0 && <span className="rounded-full border border-red-200 bg-red-100 px-1.5 py-0.5 text-red-800">{d.high} high</span>}
            {d.medium > 0 && (
              <span className="rounded-full border border-amber-200 bg-amber-100 px-1.5 py-0.5 text-amber-900">{d.medium} medium</span>
            )}
            {d.low > 0 && <span className="rounded-full border border-slate-200 bg-slate-100 px-1.5 py-0.5 text-slate-700">{d.low} low</span>}
            {d.n_events === 0 && (
              <span className="rounded-full border border-emerald-200 bg-emerald-50 px-1.5 py-0.5 text-emerald-800">quiet day</span>
            )}
            {d.coverage < 0.995 && <span className="text-[var(--color-ink-muted)]">monitored {Math.round(d.coverage * 100)}%</span>}
          </div>
          <p className="mt-1.5 text-sm leading-snug text-[var(--color-ink)]">{d.text}</p>
        </li>
      ))}
    </ol>
  );
}
