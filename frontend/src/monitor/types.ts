/**
 * Shapes returned by the /monitor routes (see api/monitor_routes.py).
 */

export type Severity = "low" | "medium" | "high";

export type MonitorEvent = {
  id: number;
  start_ts: string;
  end_ts: string;
  status: "ongoing" | "closed";
  duration_s: number;
  n_channels: number;
  channels: string[];
  subsystems: string[];
  peak_score: number;
  severity: Severity;
  summary: string;
  segments?: {
    channel: string;
    subsystem: string | null;
    start_ts: string;
    end_ts: string;
    peak_score: number;
  }[];
};

export type MonitorPhase =
  | "stopped"
  | "indexing"
  | "loading_model"
  | "warming_up"
  | "running"
  | "paused"
  | "finished"
  | "error";

export type MonitorStatus = {
  phase: MonitorPhase;
  message: string;
  error: string | null;
  mission_time: string | null;
  speed: number | null;
  achieved_speed: number | null;
  warmup_progress: number | null;
  cursor_row: number;
  total_rows: number | null;
  data_start: string | null;
  status_level: "nominal" | "warning" | "anomaly";
  current_event: MonitorEvent | null;
  events_total: number | null;
  latest_digest: DailyDigest | null;
};

/** One mission day's report, written at mission midnight. */
export type DailyDigest = {
  day: string;
  text: string;
  n_events: number;
  high: number;
  medium: number;
  low: number;
  coverage: number;
};

export type TileState = "green" | "amber" | "red";

export type SubsystemTile = {
  subsystem: string;
  label: string;
  n_channels: number;
  state: TileState;
  events_24h: number;
  ongoing_event_id: number | null;
};

export type StreamMessage = {
  seq: number;
  epoch: number;
  reset: boolean;
  status: MonitorStatus;
  health: SubsystemTile[];
  events: MonitorEvent[];
  error?: string;
};

export type TelemetrySeries = {
  channel: string;
  mean: (number | null)[];
  min: (number | null)[];
  max: (number | null)[];
};

export type TelemetryResponse = {
  start: string;
  end: string;
  normalized: boolean;
  timestamps: string[];
  series: TelemetrySeries[];
  events: Pick<MonitorEvent, "id" | "start_ts" | "end_ts" | "severity" | "status" | "channels">[];
};

export type SubsystemChannels = { subsystem: string; channels: string[] };
