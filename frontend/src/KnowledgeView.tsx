/**
 * Knowledge Base page: the documents the assistant can quote (RAG), and
 * upload of new ones (procedures, manuals, mission notes). Telemetry is never
 * uploaded here; it arrives through the live monitor.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { type KbDocument, type KbStatus, deleteKbDoc, fetchKbDocs, uploadKbDoc } from "./api";

function fmtSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

const STATE_WORDS: Record<KbStatus["state"], string> = {
  ready: "Ready",
  building: "Updating the index…",
  error: "Index update failed",
  missing: "No index yet",
};

export default function KnowledgeView() {
  const [docs, setDocs] = useState<KbDocument[]>([]);
  const [status, setStatus] = useState<KbStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<{ kind: "ok" | "error"; text: string } | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const refresh = useCallback(async () => {
    try {
      const data = await fetchKbDocs();
      setDocs(data.documents);
      setStatus(data.status);
    } catch (err) {
      setMessage({ kind: "error", text: err instanceof Error ? err.message : "Could not load documents." });
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // Poll while the index rebuilds so chunk counts appear when it is done.
  useEffect(() => {
    if (status?.state !== "building") return;
    const t = window.setTimeout(() => void refresh(), 1500);
    return () => window.clearTimeout(t);
  }, [status, refresh]);

  async function upload(files: FileList | null) {
    if (!files || files.length === 0) return;
    setBusy(true);
    setMessage(null);
    const done: string[] = [];
    try {
      for (const file of Array.from(files)) {
        const res = await uploadKbDoc(file);
        done.push(`${res.name} (${res.chunks} passages)`);
      }
      setMessage({ kind: "ok", text: `Added ${done.join(", ")}. The assistant can use it once the index is updated.` });
    } catch (err) {
      setMessage({ kind: "error", text: err instanceof Error ? err.message : "Upload failed." });
    } finally {
      setBusy(false);
      if (inputRef.current) inputRef.current.value = "";
      void refresh();
    }
  }

  async function remove(doc: KbDocument) {
    if (!window.confirm(`Remove "${doc.title}" from the knowledge base?`)) return;
    try {
      await deleteKbDoc(doc.name);
      setMessage({ kind: "ok", text: `Removed ${doc.name}.` });
    } catch (err) {
      setMessage({ kind: "error", text: err instanceof Error ? err.message : "Could not remove it." });
    }
    void refresh();
  }

  const accept = status?.pdf_supported ? ".pdf,.txt,.md" : ".txt,.md";
  const maxMb = status ? Math.round(status.max_upload_bytes / (1024 * 1024)) : 15;

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl px-4 py-6 sm:px-6">
        <h2 className="font-[family-name:var(--font-display)] text-2xl text-[var(--color-ink)]">Knowledge base</h2>
        <p className="mt-1 max-w-2xl text-sm text-[var(--color-ink-muted)]">
          Documents the assistant can quote when you ask how something works: manuals, operations procedures,
          mission notes. Answers name the document they came from. Telemetry is not uploaded here; it arrives
          through the live monitor.
        </p>

        <div className="mt-4 flex flex-wrap items-center gap-2 text-xs">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 font-medium ${
              status?.state === "error"
                ? "border-red-200 bg-red-50 text-red-800"
                : status?.state === "building"
                  ? "border-amber-200 bg-amber-50 text-amber-900"
                  : "border-emerald-200 bg-emerald-50 text-emerald-800"
            }`}
          >
            <span className={`h-1.5 w-1.5 rounded-full ${status?.state === "building" ? "animate-pulse bg-amber-500" : status?.state === "error" ? "bg-red-500" : "bg-emerald-500"}`} />
            {status ? STATE_WORDS[status.state] : "Loading…"}
          </span>
          {status?.n_chunks != null && (
            <span className="text-[var(--color-ink-muted)]">{status.n_chunks} searchable passages</span>
          )}
          {status?.error && <span className="text-red-700">{status.error}</span>}
        </div>

        {status?.uploads_enabled !== false ? (
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              void upload(e.dataTransfer.files);
            }}
            className={`mt-5 rounded-2xl border-2 border-dashed px-6 py-8 text-center transition ${
              dragging ? "border-[var(--color-accent)] bg-teal-50" : "border-[var(--color-line)] bg-white"
            }`}
          >
            <p className="text-sm text-[var(--color-ink)]">Drop a document here, or</p>
            <button
              type="button"
              disabled={busy}
              onClick={() => inputRef.current?.click()}
              className="mt-2 rounded-lg bg-[var(--color-ink)] px-4 py-2 text-sm font-medium text-white disabled:opacity-50"
            >
              {busy ? "Adding…" : "Choose a file"}
            </button>
            <input ref={inputRef} type="file" accept={accept} multiple className="hidden" onChange={(e) => void upload(e.target.files)} />
            <p className="mt-3 text-xs text-[var(--color-ink-muted)]">
              {status?.pdf_supported ? "PDF, TXT or Markdown" : "TXT or Markdown (PDF needs the pypdf package on the server)"}, up
              to {maxMb} MB. In deployment, only administrators should add documents.
            </p>
          </div>
        ) : (
          <p className="mt-5 rounded-xl border border-[var(--color-line)] bg-white px-4 py-3 text-sm text-[var(--color-ink-muted)]">
            Document upload is turned off on this server. An administrator adds documents.
          </p>
        )}

        {message && (
          <p
            className={`mt-3 rounded-lg border px-3 py-2 text-sm ${
              message.kind === "ok" ? "border-emerald-200 bg-emerald-50 text-emerald-900" : "border-red-200 bg-red-50 text-red-800"
            }`}
            role={message.kind === "error" ? "alert" : undefined}
          >
            {message.text}
          </p>
        )}

        <div className="mt-6 overflow-x-auto rounded-2xl border border-[var(--color-line)] bg-white shadow-sm">
          <table className="w-full min-w-[560px] text-left text-sm">
            <thead className="border-b border-[var(--color-line)] text-xs uppercase tracking-wide text-[var(--color-ink-muted)]">
              <tr>
                <th className="px-4 py-2.5 font-medium">Document</th>
                <th className="px-4 py-2.5 font-medium">Origin</th>
                <th className="px-4 py-2.5 font-medium">Size</th>
                <th className="px-4 py-2.5 font-medium">In index</th>
                <th className="px-4 py-2.5" />
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--color-line)]/70">
              {docs.length === 0 && (
                <tr>
                  <td colSpan={5} className="px-4 py-8 text-center text-[var(--color-ink-muted)]">No documents yet.</td>
                </tr>
              )}
              {docs.map((d) => (
                <tr key={`${d.kind}/${d.name}`}>
                  <td className="px-4 py-2.5">
                    <p className="font-medium text-[var(--color-ink)]">{d.title}</p>
                    <p className="text-xs text-[var(--color-ink-muted)]">{d.name}</p>
                  </td>
                  <td className="px-4 py-2.5 text-xs">
                    <span className={`rounded-full border px-2 py-0.5 ${d.kind === "builtin" ? "border-slate-200 bg-slate-50 text-slate-700" : "border-teal-200 bg-teal-50 text-teal-800"}`}>
                      {d.kind === "builtin" ? "Built-in" : "Uploaded"}
                    </span>
                  </td>
                  <td className="px-4 py-2.5 text-xs text-[var(--color-ink-muted)]">{fmtSize(d.size)}</td>
                  <td className="px-4 py-2.5 text-xs">
                    {d.error ? (
                      <span className="text-red-700">{d.error}</span>
                    ) : d.indexed ? (
                      <span className="text-[var(--color-ink)]">{d.chunks} passages</span>
                    ) : (
                      <span className="text-amber-800">pending</span>
                    )}
                  </td>
                  <td className="px-4 py-2.5 text-right">
                    {d.kind === "uploaded" && status?.uploads_enabled !== false && (
                      <button type="button" onClick={() => void remove(d)} className="text-xs text-red-700 hover:underline">
                        Remove
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-[var(--color-ink-muted)]">
          Channel lists and the ESA anomaly-type catalogue are answered from their tables directly, not from these documents.
        </p>
      </div>
    </div>
  );
}
