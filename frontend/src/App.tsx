/**
 * App shell: brand + tabs, the always-visible monitor status bar, alerts, and
 * four screens — Live monitor (default), Assistant (chat), Knowledge base,
 * and Evaluation (the only screen that shows ground-truth labels).
 *
 * Screens stay mounted so switching tabs keeps chat state and the live
 * stream connection.
 */
import { useState } from "react";
import AssistantView from "./AssistantView";
import EvaluationView from "./evaluation/EvaluationView";
import KnowledgeView from "./KnowledgeView";
import { AlertSettingsControl, AlertToasts, useAlertSettings } from "./monitor/Alerts";
import MonitorView from "./monitor/MonitorView";
import StatusBar from "./monitor/StatusBar";
import { useMonitorStream } from "./monitor/api";

type Tab = "monitor" | "assistant" | "knowledge" | "evaluation";

const TABS: { id: Tab; label: string }[] = [
  { id: "monitor", label: "Live monitor" },
  { id: "assistant", label: "Assistant" },
  { id: "knowledge", label: "Knowledge base" },
  { id: "evaluation", label: "Evaluation" },
];

export default function App() {
  const [tab, setTab] = useState<Tab>("monitor");
  const { status, health, events, connected, freshIds, batch } = useMonitorStream();
  const [alertSettings, setAlertSettings] = useAlertSettings();
  const [openRequest, setOpenRequest] = useState<{ n: number; eventId?: number; digests?: boolean } | null>(null);

  function openFromAlert(req: { eventId?: number; digests?: boolean }) {
    setTab("monitor");
    setOpenRequest((prev) => ({ n: (prev?.n ?? 0) + 1, ...req }));
  }

  return (
    <div className="flex h-[100dvh] flex-col overflow-hidden">
      <header className="shrink-0 border-b border-[var(--color-line)] bg-[var(--color-panel)] px-4 py-3 sm:px-6">
        <div className="mx-auto flex max-w-[1500px] flex-col gap-3">
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
            <div className="leading-tight">
              <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-[var(--color-accent-dark)]">
                ESA Mission1 · Telemanom
              </p>
              <h1 className="font-[family-name:var(--font-display)] text-xl text-[var(--color-ink)] sm:text-2xl">
                Satellite Anomaly Monitor
              </h1>
            </div>
            <nav className="flex rounded-xl border border-[var(--color-line)] bg-[var(--color-surface)] p-1" aria-label="Screens">
              {TABS.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setTab(t.id)}
                  aria-current={tab === t.id ? "page" : undefined}
                  className={`rounded-lg px-3.5 py-1.5 text-sm font-medium transition ${
                    tab === t.id
                      ? "bg-white text-[var(--color-ink)] shadow-sm"
                      : "text-[var(--color-ink-muted)] hover:text-[var(--color-ink)]"
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </nav>
            <div className="ml-auto">
              <AlertSettingsControl settings={alertSettings} onChange={setAlertSettings} />
            </div>
          </div>
          <StatusBar status={status} connected={connected} />
        </div>
      </header>

      <div className={`min-h-0 flex-1 ${tab === "monitor" ? "" : "hidden"}`}>
        <MonitorView status={status} health={health} events={events} freshIds={freshIds} openRequest={openRequest} />
      </div>
      <div className={`min-h-0 flex-1 ${tab === "assistant" ? "" : "hidden"}`}>
        <AssistantView />
      </div>
      <div className={`min-h-0 flex-1 ${tab === "knowledge" ? "" : "hidden"}`}>
        <KnowledgeView />
      </div>
      <div className={`min-h-0 flex-1 ${tab === "evaluation" ? "" : "hidden"}`}>
        <EvaluationView active={tab === "evaluation"} />
      </div>
      <AlertToasts
        batch={batch}
        status={status}
        settings={alertSettings}
        onOpenEvent={(id) => openFromAlert({ eventId: id })}
        onOpenDigests={() => openFromAlert({ digests: true })}
      />
    </div>
  );
}
