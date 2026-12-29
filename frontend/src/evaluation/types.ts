/** Shapes returned by GET /evaluation (see evaluation/live.py). */
import type { Severity } from "../monitor/types";

export type EvalScope = "all" | "anomaly";
export type LabelStatus = "detected" | "missed" | "pending";

export interface LabelledAnomaly {
  id: string;
  category: string;
  class: string;
  subclass: string;
  start: string;
  end: string;
  duration_s: number;
  channels: string[];
  status: LabelStatus;
  watched_fraction: number;
  partly_watched: boolean;
  event_ids: number[];
  /** First matching alarm's start minus the labelled start (negative = before). */
  delay_s: number | null;
  channel_match: boolean | null;
}

export interface FalseAlarm {
  id: number;
  start_ts: string;
  end_ts: string;
  duration_s: number;
  channels: string[];
  severity: Severity;
  status: string;
  summary: string;
}

export interface EvalSummary {
  labels: number;
  detected: number;
  missed: number;
  pending: number;
  partly_watched: number;
  outside_watched: number;
  events: number;
  matched_events: number;
  false_alarms: number;
  redundant: number;
  recall: number | null;
  precision: number | null;
  f0_5: number | null;
  alarming_precision: number | null;
  channel_match: number;
  median_delay_s: number | null;
  early: number;
  late: number;
}

export interface LabReference {
  recall: number;
  detected: number;
  labels: number;
  alarming_precision: number;
  ew_precision: number;
  period: string;
}

export interface EvaluationResult {
  available: true;
  scope: EvalScope;
  scope_label: string;
  labels_file: string;
  coverage: {
    periods: number;
    watched_s: number;
    first: string | null;
    last: string | null;
    settled_until: string | null;
  };
  summary: EvalSummary;
  by_category: { category: string; labels: number; detected: number; missed: number; pending: number }[];
  lab_reference: LabReference | null;
  labels: LabelledAnomaly[];
  false_alarms: FalseAlarm[];
}

export type EvaluationResponse = EvaluationResult | { available: false; reason: string };
