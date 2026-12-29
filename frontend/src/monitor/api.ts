/**
 * Live monitor client: REST helpers + a hook that follows the server stream.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { getApiBase } from "../api";
import type {
  DailyDigest,
  MonitorEvent,
  MonitorStatus,
  StreamMessage,
  SubsystemChannels,
  SubsystemTile,
  TelemetryResponse,
} from "./types";

const MAX_EVENTS = 300;

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`${getApiBase()}${path}`);
  if (!response.ok) {
    throw new Error(`Request failed (${response.status})`);
  }
  return (await response.json()) as T;
}

export async function fetchEvents(limit = 150): Promise<MonitorEvent[]> {
  const data = await getJson<{ events: MonitorEvent[] }>(`/monitor/events?limit=${limit}`);
  return data.events;
}

export async function fetchEvent(id: number): Promise<MonitorEvent> {
  return getJson<MonitorEvent>(`/monitor/events/${id}`);
}

export async function fetchDigests(limit = 30): Promise<DailyDigest[]> {
  const data = await getJson<{ digests: DailyDigest[] }>(`/monitor/digests?limit=${limit}`);
  return data.digests;
}

export async function fetchChannels(): Promise<SubsystemChannels[]> {
  const data = await getJson<{ subsystems: SubsystemChannels[] }>("/monitor/channels");
  return data.subsystems;
}

export async function fetchTelemetry(options: {
  channels: string[];
  start?: string;
  end?: string;
  hours?: number;
}): Promise<TelemetryResponse> {
  const params = new URLSearchParams({ channels: options.channels.join(",") });
  if (options.start) params.set("start", options.start);
  if (options.end) params.set("end", options.end);
  if (options.hours) params.set("hours", String(options.hours));
  return getJson<TelemetryResponse>(`/monitor/telemetry?${params.toString()}`);
}

export type ControlAction =
  | { action: "pause" | "resume" | "start" }
  | { action: "speed"; speed: number | null }
  | { action: "jump"; mission_time: string };

export async function sendControl(body: ControlAction): Promise<MonitorStatus> {
  const response = await fetch(`${getApiBase()}/monitor/control`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    let detail = "The monitor did not accept that.";
    try {
      detail = ((await response.json()) as { detail?: string }).detail ?? detail;
    } catch {
      // keep default
    }
    throw new Error(detail);
  }
  return (await response.json()) as MonitorStatus;
}

function mergeEvents(list: MonitorEvent[], updates: MonitorEvent[]): MonitorEvent[] {
  const byId = new Map(list.map((e) => [e.id, e]));
  for (const e of updates) {
    byId.set(e.id, e);
  }
  return [...byId.values()]
    .sort((a, b) => (a.start_ts < b.start_ts ? 1 : a.start_ts > b.start_ts ? -1 : b.id - a.id))
    .slice(0, MAX_EVENTS);
}

/**
 * Follows GET /monitor/stream (server-sent events). Keeps the latest status,
 * subsystem tiles and the event list, and marks events that just appeared.
 */
export function useMonitorStream() {
  const [status, setStatus] = useState<MonitorStatus | null>(null);
  const [health, setHealth] = useState<SubsystemTile[]>([]);
  const [events, setEvents] = useState<MonitorEvent[]>([]);
  const [connected, setConnected] = useState(false);
  const [freshIds, setFreshIds] = useState<Set<number>>(new Set());
  /** Events changed by the live stream (not by a reload after a jump), for alerts. */
  const [batch, setBatch] = useState<{ n: number; events: MonitorEvent[] }>({ n: 0, events: [] });
  const known = useRef<Set<number>>(new Set());
  const loadedOnce = useRef(false);

  const markFresh = useCallback((ids: number[]) => {
    if (ids.length === 0) return;
    setFreshIds((prev) => new Set([...prev, ...ids]));
    window.setTimeout(() => {
      setFreshIds((prev) => {
        const next = new Set(prev);
        ids.forEach((id) => next.delete(id));
        return next;
      });
    }, 6000);
  }, []);

  useEffect(() => {
    const source = new EventSource(`${getApiBase()}/monitor/stream`);
    source.onopen = () => setConnected(true);
    source.onerror = () => setConnected(false); // EventSource reconnects by itself
    source.onmessage = (message) => {
      let data: StreamMessage;
      try {
        data = JSON.parse(message.data) as StreamMessage;
      } catch {
        return;
      }
      if (data.error || !data.status) return;
      setConnected(true);
      setStatus(data.status);
      setHealth(data.health);
      if (data.reset) {
        fetchEvents()
          .then((list) => {
            const fresh = loadedOnce.current ? list.filter((e) => !known.current.has(e.id)).map((e) => e.id) : [];
            known.current = new Set(list.map((e) => e.id));
            loadedOnce.current = true;
            setEvents(list);
            markFresh(fresh);
          })
          .catch(() => undefined);
      } else if (data.events.length > 0) {
        const fresh = data.events.filter((e) => !known.current.has(e.id)).map((e) => e.id);
        data.events.forEach((e) => known.current.add(e.id));
        setEvents((prev) => mergeEvents(prev, data.events));
        markFresh(fresh);
        setBatch((b) => ({ n: b.n + 1, events: data.events }));
      }
    };
    return () => source.close();
  }, [markFresh]);

  return { status, health, events, connected, freshIds, batch };
}
