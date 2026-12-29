/**
 * Map internal tool names to plain language for satellite analysts.
 *
 * Technical tool ids (retrieve_knowledge, …) stay in the API response;
 * the UI shows these labels instead.
 */

const LABELS: Record<string, { title: string; detail: string }> = {
  retrieve_knowledge: {
    title: "Looked up system facts",
    detail: "Searched the project knowledge base for an answer.",
  },
  lookup_channels: {
    title: "Looked up the channel table",
    detail: "Read which channels belong to which subsystem and which are monitored.",
  },
  lookup_anomaly_types: {
    title: "Looked up the anomaly catalogue",
    detail: "Read ESA's catalogue of annotated anomaly types.",
  },
  query_anomalies: {
    title: "Counted detected anomalies",
    detail: "Read the live monitor's event log for the requested period.",
  },
  explain_event: {
    title: "Opened an anomaly event",
    detail: "Read the event's times, severity and the channels involved.",
  },
  system_status: {
    title: "Checked the current status",
    detail: "Read the monitor's state, the ongoing event and the last 24 hours.",
  },
  daily_summary: {
    title: "Summarised a mission day",
    detail: "Counted the day's anomalies by severity, subsystem and channel.",
  },
};

/**
 * Return a friendly title + detail for a tool id.
 * Unknown tools fall back to a soft generic label (still readable).
 */
export function labelForTool(toolName: string): { title: string; detail: string } {
  const known = LABELS[toolName];
  if (known) {
    return known;
  }
  return {
    title: "Completed a system step",
    detail: `Internal step: ${toolName}`,
  };
}
