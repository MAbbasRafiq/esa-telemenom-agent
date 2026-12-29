"""Daily digest: a short report of one mission day, made at mission midnight.

`day_stats` is shared with the assistant's daily_summary tool, so the digest
on screen and the agent's answer always agree.
"""
from __future__ import annotations

from collections import Counter
from typing import List, Optional

import pandas as pd

from .events import human_duration
from .store import EventStore

SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3}


def _label(name: str) -> str:
    return name.replace("_", " ")


def covered_fraction(store: EventStore, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Share of [start, end) the monitor watched (0–1)."""
    total = (end - start).total_seconds()
    if total <= 0:
        return 0.0
    watched = 0.0
    for p in store.coverage(start, end):
        a = max(pd.Timestamp(p["start_ts"]), start)
        b = min(pd.Timestamp(p["end_ts"]), end)
        watched += max(0.0, (b - a).total_seconds())
    return min(1.0, watched / total)


def day_stats(store: EventStore, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """Events that started in [start, end) and the numbers a summary needs."""
    events = [e for e in store.query(start=start, end=end, limit=100000, newest_first=False)
              if pd.Timestamp(e["start_ts"]) >= start]
    sev = Counter(e["severity"] for e in events)
    out = {
        "events": events,
        "n": len(events),
        "high": sev.get("high", 0),
        "medium": sev.get("medium", 0),
        "low": sev.get("low", 0),
        "coverage": covered_fraction(store, start, end),
        "longest": max(events, key=lambda e: e["duration_s"]) if events else None,
        "widest": max(events, key=lambda e: e["n_channels"]) if events else None,
        "serious": [e for e in events if SEVERITY_RANK[e["severity"]] >= 2],
        "subsystems": Counter(s for e in events for s in e["subsystems"]),
        "channels": Counter(c for e in events for c in e["channels"]),
        "total_s": sum(e["duration_s"] for e in events),
    }
    return out


def digest_text(day: pd.Timestamp, st: dict) -> str:
    """Plain-English digest, a few short sentences."""
    head = f"{day:%A %d %B %Y}"
    cov = st["coverage"]
    if cov <= 0:
        return f"{head}: not monitored."
    parts: List[str] = []
    if cov < 0.995:
        parts.append(f"Monitored {round(cov * 100)}% of the day.")
    n = st["n"]
    if n == 0:
        parts.append("No anomalies detected.")
        return f"{head}: " + " ".join(parts)
    sev = ", ".join(f"{st[k]} {k}" for k in ("high", "medium", "low") if st[k])
    parts.append(f"{n} anomal{'y' if n == 1 else 'ies'} ({sev}).")
    lg = st["longest"]
    parts.append(
        f"Longest {human_duration(lg['duration_s'])} from {pd.Timestamp(lg['start_ts']):%H:%M} "
        f"in {', '.join(_label(s) for s in lg['subsystems'])}."
    )
    if st["serious"]:
        times = ", ".join(f"{pd.Timestamp(e['start_ts']):%H:%M}" for e in st["serious"][:5])
        parts.append(f"Medium or high at {times}.")
    if st["subsystems"]:
        sub, cnt = st["subsystems"].most_common(1)[0]
        parts.append(f"Most involved: {_label(sub)} ({cnt} of {n}).")
    return f"{head}: " + " ".join(parts)


def make_digest(store: EventStore, day: pd.Timestamp) -> Optional[dict]:
    """Build and save the digest for the mission day starting at ``day``."""
    day = pd.Timestamp(day).normalize()
    st = day_stats(store, day, day + pd.Timedelta(days=1))
    if st["coverage"] <= 0:
        return None
    record = {
        "day": day.strftime("%Y-%m-%d"),
        "text": digest_text(day, st),
        "n_events": st["n"],
        "high": st["high"],
        "medium": st["medium"],
        "low": st["low"],
        "coverage": round(st["coverage"], 3),
    }
    store.save_digest(record)
    return record
