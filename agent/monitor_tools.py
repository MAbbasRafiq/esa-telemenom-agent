"""Assistant tools over the live monitor's event database.

Counts and times come from SQL over `data/monitor.sqlite` (exact), never from
RAG. Every tool states the mission time it used, the period it resolved
"today" / "last 6 hours" to, and how much of that period was actually
monitored, so "no anomalies" is never confused with "not watched yet".

Each `*_text` function takes the store and mission time explicitly (easy to
test); the `tool_*` wrappers fetch them from `monitor.access`.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import pandas as pd

from monitor import access
from monitor.digest import day_stats
from monitor.events import HIGH_CHANNELS, LONG_EVENT_S, MEDIUM_CHANNELS, human_duration
from monitor.store import EventStore

SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3}
LIST_LIMIT = 25
FMT = "%Y-%m-%d %H:%M"

NO_CLOCK = (
    "The monitor has not processed any telemetry yet, so there is no mission time "
    "and no anomalies to report."
)


class ToolInputError(ValueError):
    """Bad tool arguments, reported back to the LLM as plain text."""


# -- argument normalisation ---------------------------------------------------


def norm_channel(value: Optional[str]) -> Optional[str]:
    """'17', 'Ch 17', 'channel 17', 'channel_17' → 'channel_17'."""
    if not value:
        return None
    m = re.search(r"(\d+)", str(value))
    if not m:
        raise ToolInputError(f"Could not read a channel number from {value!r}.")
    return f"channel_{int(m.group(1))}"


def norm_subsystem(value: Optional[str]) -> Optional[str]:
    """'6', 'Subsystem 6', 'subsystem_6' → 'subsystem_6'."""
    if not value:
        return None
    m = re.search(r"(\d+)", str(value))
    if not m:
        raise ToolInputError(f"Could not read a subsystem number from {value!r}.")
    return f"subsystem_{int(m.group(1))}"


def norm_severity(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    v = str(value).strip().lower()
    if v in ("any", "all", "none"):
        return None
    if v not in SEVERITY_RANK:
        raise ToolInputError("min_severity must be low, medium or high.")
    return v


def _label(name: str) -> str:
    """'subsystem_6' → 'subsystem 6'; 'channel_17' → 'channel 17'."""
    return name.replace("_", " ")


def _ts(value: str) -> pd.Timestamp:
    return pd.Timestamp(value)


def _fmt(ts) -> str:
    return pd.Timestamp(ts).strftime(FMT)


# -- time windows -----------------------------------------------------------------


@dataclass
class Window:
    start: Optional[pd.Timestamp]   # None = from the first monitored data
    end: pd.Timestamp               # exclusive; never after the mission clock
    label: str                      # how the period was understood
    capped: bool                    # requested end was in the replay's future


def _parse_day(day: str, now: pd.Timestamp) -> pd.Timestamp:
    d = day.strip().lower()
    today = now.normalize()
    if d in ("today", "now", "this day"):
        return today
    if d == "yesterday":
        return today - pd.Timedelta(days=1)
    m = re.fullmatch(r"(\d+)\s*days?\s*ago", d)
    if m:
        return today - pd.Timedelta(days=int(m.group(1)))
    try:
        return pd.Timestamp(day).normalize()
    except (ValueError, TypeError) as exc:
        raise ToolInputError(
            f"Could not read the day {day!r}; use YYYY-MM-DD, 'today' or 'yesterday'."
        ) from exc


def _parse_time(value: str, now: pd.Timestamp, what: str) -> pd.Timestamp:
    v = value.strip().lower()
    if v in ("now", "current", "today"):
        return now if v != "today" else now.normalize()
    try:
        return pd.Timestamp(value)
    except (ValueError, TypeError) as exc:
        raise ToolInputError(f"Could not read {what} {value!r}; use YYYY-MM-DD HH:MM.") from exc


def resolve_window(
    now: pd.Timestamp,
    day: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    last_hours: Optional[float] = None,
) -> Window:
    """Turn the tool's period arguments into one concrete mission-time window."""
    if last_hours:
        hours = float(last_hours)
        if hours <= 0:
            raise ToolInputError("last_hours must be positive.")
        w_start = now - pd.Timedelta(hours=hours)
        return Window(w_start, now, f"last {hours:g} hours ({_fmt(w_start)} to {_fmt(now)})", False)

    if day:
        d0 = _parse_day(day, now)
        d1 = d0 + pd.Timedelta(days=1)
        if d0 > now:
            raise ToolInputError(
                f"{d0:%Y-%m-%d} has not been reached by the replay yet "
                f"(mission time is {_fmt(now)})."
            )
        capped = d1 > now
        label = f"{d0:%Y-%m-%d} ({d0:%A})" + (f", so far (up to {_fmt(now)})" if capped else "")
        return Window(d0, min(d1, now), label, capped)

    if start or end:
        w_start = _parse_time(start, now, "start") if start else None
        w_end = _parse_time(end, now, "end") if end else now
        if w_start is not None and w_end <= w_start:
            # A bare date as end ("2010-06-22") means the whole of that day.
            if end and len(end.strip()) <= 10:
                w_end = w_end + pd.Timedelta(days=1)
            if w_end <= w_start:
                raise ToolInputError("end must be after start.")
        if w_start is not None and w_start > now:
            raise ToolInputError(
                f"{_fmt(w_start)} has not been reached by the replay yet (mission time is {_fmt(now)})."
            )
        capped = w_end > now
        w_end = min(w_end, now)
        label = f"{_fmt(w_start) if w_start is not None else 'start of monitoring'} to {_fmt(w_end)}"
        if capped:
            label += " (the rest is still in the replay's future)"
        return Window(w_start, w_end, label, capped)

    return Window(None, now, f"everything monitored so far (up to {_fmt(now)})", False)


def coverage_note(store: EventStore, win: Window) -> Tuple[str, float]:
    """How much of the window the monitor actually watched, in words."""
    periods = store.coverage(win.start, win.end)
    if win.start is None:
        if not periods:
            return "Monitored: nothing yet.", 0.0
        first = _ts(periods[0]["start_ts"])
        gaps = len(periods) - 1
        txt = f"Monitored: from {_fmt(first)} to {_fmt(win.end)}"
        txt += f" with {gaps} gap(s) where the replay jumped." if gaps else " without gaps."
        return txt, 1.0

    total = (win.end - win.start).total_seconds()
    if total <= 0:
        return "Monitored: (empty period).", 0.0
    watched = 0.0
    for p in periods:
        a = max(_ts(p["start_ts"]), win.start)
        b = min(_ts(p["end_ts"]), win.end)
        watched += max(0.0, (b - a).total_seconds())
    frac = min(1.0, watched / total)
    if frac >= 0.995:
        return "Monitored: the whole period (100%).", 1.0
    if frac <= 0.0:
        return ("Monitored: NONE of this period. The replay never covered it, so the "
                "monitor cannot say whether anomalies happened."), 0.0
    spans = ", ".join(
        f"{_fmt(max(_ts(p['start_ts']), win.start))} to {_fmt(min(_ts(p['end_ts']), win.end))}"
        for p in periods
    )
    return (f"Monitored: only {round(frac * 100)}% of this period ({spans}); "
            "anomalies outside those times are unknown."), frac


# -- shared formatting -----------------------------------------------------------


def _event_row(e: dict) -> str:
    chans = e["channels"]
    shown = ", ".join(_label(c) for c in chans[:6]) + (f" +{len(chans) - 6} more" if len(chans) > 6 else "")
    status = "ongoing" if e["status"] == "ongoing" else ""
    end = "ongoing" if status else _fmt(e["end_ts"])
    return (f"| #{e['id']} | {_fmt(e['start_ts'])} | {end} | {human_duration(e['duration_s'])} | "
            f"{e['severity']} | {e['n_channels']} ({shown}) | "
            f"{', '.join(_label(s) for s in e['subsystems'])} |")


TABLE_HEAD = ("| Event | Start | End | Duration | Severity | Channels | Subsystems |\n"
              "|---|---|---|---|---|---|---|")


def _ref(e: dict, word: str = "at") -> str:
    return "#{} {} {}".format(e["id"], word, _fmt(e["start_ts"]))


def _sev_counts(events: Sequence[dict]) -> str:
    c = Counter(e["severity"] for e in events)
    return f"high {c.get('high', 0)}, medium {c.get('medium', 0)}, low {c.get('low', 0)}"


def _header(now: pd.Timestamp) -> str:
    return (f"Mission time now: {_fmt(now)} ({now:%A}). Times are the satellite's mission clock; "
            f"'today' = {now:%Y-%m-%d}.")


def _filtered(store: EventStore, win: Window, channel, subsystem, min_sev) -> List[dict]:
    events = store.query(start=win.start, end=win.end, channel=channel, subsystem=subsystem,
                         limit=100000, newest_first=False)
    if min_sev:
        events = [e for e in events if SEVERITY_RANK[e["severity"]] >= SEVERITY_RANK[min_sev]]
    return events


# -- tools ----------------------------------------------------------------------------


def query_anomalies_text(
    store: EventStore,
    now: Optional[pd.Timestamp],
    day: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    last_hours: Optional[float] = None,
    channel: Optional[str] = None,
    subsystem: Optional[str] = None,
    min_severity: Optional[str] = None,
) -> str:
    if now is None:
        return NO_CLOCK
    try:
        ch, sub, sev = norm_channel(channel), norm_subsystem(subsystem), norm_severity(min_severity)
        win = resolve_window(now, day, start, end, last_hours)
    except ToolInputError as exc:
        return f"{_header(now)}\nCannot answer: {exc}"

    events = _filtered(store, win, ch, sub, sev)
    started = [e for e in events if win.start is None or _ts(e["start_ts"]) >= win.start]
    carried = [e for e in events if e not in started]
    cov_txt, cov = coverage_note(store, win)

    filters = [f for f in (ch and _label(ch), sub and _label(sub), sev and f"{sev} severity or worse") if f]
    lines = [
        _header(now),
        f"Period: {win.label}.",
        f"Filters: {', '.join(filters)}." if filters else "Filters: none (all channels, all severities).",
        cov_txt,
        f"Anomalies that started in this period: {len(started)} ({_sev_counts(started)}).",
    ]
    if carried:
        lines.append(
            f"Also already in progress when the period began: {len(carried)} "
            f"({', '.join(_ref(e, 'from') for e in carried)})."
        )
    ongoing = [e for e in started + carried if e["status"] == "ongoing"]
    if ongoing:
        lines.append(f"Still ongoing now: {', '.join('#' + str(e['id']) for e in ongoing)}.")

    first = win.start if win.start is not None else (_ts(started[0]["start_ts"]) if started else win.end)
    if started and (win.end - first).total_seconds() > 86400:
        by_day = Counter(_ts(e["start_ts"]).strftime("%Y-%m-%d") for e in started)
        lines.append("Per day: " + ", ".join(f"{d}: {n}" for d, n in sorted(by_day.items())) + ".")

    if started:
        shown = started if len(started) <= LIST_LIMIT else started[-LIST_LIMIT:]
        if len(started) > LIST_LIMIT:
            lines.append(f"Listing the latest {LIST_LIMIT} of {len(started)}; ask for a shorter period for the rest.")
        lines += [TABLE_HEAD, *(_event_row(e) for e in shown)]
    elif cov > 0:
        lines.append("No anomalies were detected in the monitored part of this period.")
    return "\n".join(lines)


def _severity_reason(e: dict) -> str:
    n, dur = e["n_channels"], e["duration_s"]
    if e["severity"] == "high":
        return f"high because {n} channels deviated together (rule: {HIGH_CHANNELS} or more channels)"
    if e["severity"] == "medium":
        if n >= MEDIUM_CHANNELS:
            return (f"medium because {n} channels deviated (rule: {MEDIUM_CHANNELS} to "
                    f"{HIGH_CHANNELS - 1} channels, or lasting {LONG_EVENT_S // 3600} h or more)")
        return f"medium because it lasted {human_duration(dur)} (rule: {LONG_EVENT_S // 3600} h or more)"
    return (f"low: {n} channel(s) for {human_duration(dur)} (rule: fewer than {MEDIUM_CHANNELS} "
            f"channels and under {LONG_EVENT_S // 3600} h)")


def explain_event_text(store: EventStore, now: Optional[pd.Timestamp], event_id: int) -> str:
    try:
        eid = int(str(event_id).lstrip("#"))
    except ValueError:
        return f"Cannot read an event number from {event_id!r}."
    e = store.get(eid)
    if e is None:
        return (f"Event #{eid} does not exist (it may have been removed when the replay jumped "
                "backwards). Use query_anomalies to list current events.")
    lines = [_header(now) if now is not None else "",
             f"Event #{e['id']}: {e['summary']}",
             f"Status: {e['status']}. Start {_fmt(e['start_ts'])}, "
             f"{'still going' if e['status'] == 'ongoing' else 'end ' + _fmt(e['end_ts'])}, "
             f"duration {human_duration(e['duration_s'])}.",
             f"Severity: {_severity_reason(e)}.",
             f"Subsystems: {', '.join(_label(s) for s in e['subsystems'])}.",
             f"Peak Telemanom score: {e['peak_score']:.2f} (how far the worst error went above "
             "its threshold; kept for information, not used for severity).",
             "Per-channel alarm periods (when each channel's forecast error crossed its threshold):",
             "| Channel | Subsystem | From | To | Peak score |", "|---|---|---|---|---|"]
    for s in e["segments"]:
        lines.append(f"| {_label(s['channel'])} | {_label(s['subsystem'] or '?')} | {_fmt(s['start_ts'])} | "
                     f"{_fmt(s['end_ts'])} | {s['peak_score']:.2f} |")
    before = store.query(end=_ts(e["start_ts"]), limit=1)
    after = store.query(start=_ts(e["end_ts"]), limit=100000, newest_first=False)
    after = [x for x in after if x["id"] != e["id"] and _ts(x["start_ts"]) >= _ts(e["end_ts"])]
    if before and before[0]["id"] != e["id"]:
        b = before[0]
        lines.append(f"Previous event: #{b['id']} at {_fmt(b['start_ts'])} ({b['severity']}).")
    if after:
        lines.append(f"Next event: #{after[0]['id']} at {_fmt(after[0]['start_ts'])} ({after[0]['severity']}).")
    lines.append("The monitor detects that telemetry differs from the model's forecast; it does not "
                 "know the physical cause.")
    return "\n".join(x for x in lines if x)


SPEED_WORDS = {1.0: "real time", 60.0: "1 mission-hour per minute", 600.0: "10 mission-minutes per second",
               2880.0: "1 mission-day per 30 s"}


def system_status_text(store: EventStore, now: Optional[pd.Timestamp], svc=None) -> str:
    lines: List[str] = []
    if svc is not None:
        st = svc.status()
        phase = st["phase"]
        words = {"running": "running", "paused": "paused", "warming_up": "warming up after a start or jump",
                 "indexing": "indexing the telemetry file", "loading_model": "loading the model",
                 "finished": "finished (end of the telemetry file)", "stopped": "stopped",
                 "error": f"in error: {st.get('error')}"}.get(phase, phase)
        speed = st.get("speed")
        sp = "as fast as possible" if speed is None else SPEED_WORDS.get(float(speed), f"{speed:g}x real time")
        lines.append(f"Monitor: {words}; replay speed {sp}.")
    else:
        lines.append("Monitor: not running in this process; reporting what the database holds.")
    if now is None:
        lines.append(NO_CLOCK)
        return "\n".join(lines)
    lines.insert(0, _header(now))

    ongoing = store.query(status="ongoing", limit=10)
    if ongoing:
        worst = max(ongoing, key=lambda e: SEVERITY_RANK[e["severity"]])
        overall = "Anomaly in progress" if SEVERITY_RANK[worst["severity"]] >= 2 else "Minor deviation"
        lines.append(f"Overall: {overall}.")
        lines += [TABLE_HEAD, *(_event_row(e) for e in ongoing)]
    else:
        lines.append("Overall: all systems nominal (no anomaly in progress).")

    day_ago = now - pd.Timedelta(hours=24)
    recent = store.query(start=day_ago, end=now, limit=100000)
    recent_started = [e for e in recent if _ts(e["start_ts"]) >= day_ago]
    lines.append(f"Last 24 hours ({_fmt(day_ago)} to {_fmt(now)}): {len(recent_started)} anomalies "
                 f"({_sev_counts(recent_started)}).")
    if recent_started:
        last = max(recent_started, key=lambda e: e["start_ts"])
        lines.append(f"Most recent: #{last['id']} at {_fmt(last['start_ts'])}, {last['severity']}, "
                     f"{human_duration(last['duration_s'])}.")
    subs = Counter(s for e in recent_started for s in e["subsystems"])
    if subs:
        lines.append("Subsystems involved in the last 24 h: "
                     + ", ".join(f"{_label(s)} ({n})" for s, n in subs.most_common()) + ".")

    periods = store.coverage()
    if periods:
        lines.append(f"Monitored overall: {_fmt(periods[0]['start_ts'])} to {_fmt(periods[-1]['end_ts'])}"
                     + (f", {len(periods) - 1} gap(s) from jumps." if len(periods) > 1 else ", no gaps."))
    lines.append(f"Total anomalies stored: {store.count()}.")
    return "\n".join(lines)


def daily_summary_text(store: EventStore, now: Optional[pd.Timestamp], day: Optional[str] = "today") -> str:
    if now is None:
        return NO_CLOCK
    try:
        win = resolve_window(now, day=day or "today")
    except ToolInputError as exc:
        return f"{_header(now)}\nCannot answer: {exc}"
    st = day_stats(store, win.start, win.end)   # same numbers as the on-screen digest
    started = st["events"]
    cov_txt, cov = coverage_note(store, win)
    lines = [_header(now), f"Daily summary for {win.label}.", cov_txt,
             f"Anomalies that started this day: {len(started)} ({_sev_counts(started)})."]

    prev = resolve_window(now, start=str(win.start - pd.Timedelta(days=1)), end=str(win.start))
    prev_events = day_stats(store, prev.start, prev.end)["events"]
    if coverage_note(store, prev)[1] > 0.99:
        lines.append(f"Previous day ({prev.start:%Y-%m-%d}): {len(prev_events)} anomalies "
                     f"({_sev_counts(prev_events)}).")

    if not started:
        if cov > 0:
            lines.append("No anomalies were detected in the monitored part of this day.")
        return "\n".join(lines)

    serious, longest, widest = st["serious"], st["longest"], st["widest"]
    subs, chans, total_s = st["subsystems"], st["channels"], st["total_s"]
    hours = Counter(_ts(e["start_ts"]).hour for e in started)
    lines += [
        f"First at {_fmt(started[0]['start_ts'])}, last at {_fmt(started[-1]['start_ts'])}.",
        f"Medium or high: {len(serious)}" + (f" ({', '.join(_ref(e) for e in serious)})." if serious else "."),
        f"Longest: #{longest['id']} at {_fmt(longest['start_ts'])}, {human_duration(longest['duration_s'])}.",
        f"Most channels: #{widest['id']} at {_fmt(widest['start_ts'])}, {widest['n_channels']} "
        f"channel{'s' if widest['n_channels'] != 1 else ''}.",
        f"Total time with an anomaly: {human_duration(total_s)}.",
        "By subsystem (events touching it): " + ", ".join(f"{_label(s)} {n}" for s, n in subs.most_common()) + ".",
        "Channels most often involved: " + ", ".join(f"{_label(c)} {n}" for c, n in chans.most_common(5)) + ".",
    ]
    if hours.most_common(1)[0][1] >= 2:
        lines.append("Busiest hour: " + ", ".join(f"{h:02d}:00 ({n})" for h, n in hours.most_common(2)) + ".")
    lines += [
        TABLE_HEAD, *(_event_row(e) for e in started[-LIST_LIMIT:]),
    ]
    return "\n".join(lines)


# -- wrappers used by the LangChain tools -------------------------------------------


def tool_query_anomalies(**kwargs) -> str:
    return query_anomalies_text(access.store(), access.mission_time(), **kwargs)


def tool_explain_event(event_id: int) -> str:
    return explain_event_text(access.store(), access.mission_time(), event_id)


def tool_system_status() -> str:
    return system_status_text(access.store(), access.mission_time(), access.service())


def tool_daily_summary(day: Optional[str] = "today") -> str:
    return daily_summary_text(access.store(), access.mission_time(), day)


def mission_clock_line() -> str:
    """One line for prompts: the current mission time, or that there is none yet."""
    try:
        now = access.mission_time()
    except Exception:
        now = None
    if now is None:
        return "Mission time: unknown (the monitor has not processed telemetry yet)."
    return (f"Current mission time: {_fmt(now)} ({now:%A}). 'Today' means {now:%Y-%m-%d}, "
            f"'yesterday' means {(now - pd.Timedelta(days=1)):%Y-%m-%d}; all times are mission time.")
