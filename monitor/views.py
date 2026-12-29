"""Read-side helpers for the dashboard: subsystem health and plot series."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .store import EventStore

SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3}


def subsystem_channels(subsystem_of: Dict[str, str], targets: Sequence[str]) -> Dict[str, List[str]]:
    """Target channels grouped by subsystem, subsystems in numeric order."""
    out: Dict[str, List[str]] = {}
    for ch in targets:
        out.setdefault(subsystem_of.get(ch, "unassigned"), []).append(ch)
    return dict(sorted(out.items(), key=lambda kv: (len(kv[0]), kv[0])))


def subsystem_health(
    store: EventStore,
    groups: Dict[str, List[str]],
    mission_ts: Optional[pd.Timestamp],
    hours: float = 24.0,
    recent_hours: float = 6.0,
) -> List[dict]:
    """One tile per subsystem.

    red    an event involving it is ongoing (medium or high)
    amber  an ongoing low-severity event, or a medium/high one ended < 6 h ago
    green  otherwise
    """
    tiles = []
    events: List[dict] = []
    if mission_ts is not None:
        start = mission_ts - pd.Timedelta(hours=hours)
        events = store.query(start=start, end=mission_ts + pd.Timedelta(seconds=1), limit=2000)
    recent_cut = (mission_ts - pd.Timedelta(hours=recent_hours)).strftime("%Y-%m-%d %H:%M:%S") \
        if mission_ts is not None else ""
    for name, channels in groups.items():
        mine = [e for e in events if name in e["subsystems"]]
        ongoing = [e for e in mine if e["status"] == "ongoing"]
        worst_ongoing = max((SEVERITY_RANK[e["severity"]] for e in ongoing), default=0)
        recent_serious = any(
            e["status"] == "closed" and SEVERITY_RANK[e["severity"]] >= 2 and e["end_ts"] >= recent_cut
            for e in mine
        )
        if worst_ongoing >= 2:
            state = "red"
        elif worst_ongoing == 1 or recent_serious:
            state = "amber"
        else:
            state = "green"
        tiles.append({
            "subsystem": name,
            "label": name.replace("_", " ").capitalize(),
            "n_channels": len(channels),
            "state": state,
            "events_24h": len(mine),
            "ongoing_event_id": ongoing[0]["id"] if ongoing else None,
        })
    return tiles


def _clean(values: np.ndarray) -> List[Optional[float]]:
    return [None if (v is None or not math.isfinite(v)) else round(float(v), 5) for v in values]


def telemetry_series(
    store: EventStore,
    targets: Sequence[str],
    means: np.ndarray,
    stds: np.ndarray,
    channels: Sequence[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    normalize: bool = True,
    max_points: int = 600,
) -> dict:
    """Plot data for `channels` in [start, end), plus overlapping events for shading.

    normalize=True rescales each channel to its training average (0) and
    standard deviation (1), so channels with different units share one axis.
    """
    channels = [c for c in channels if c in targets]
    ts, mean, mn, mx = store.telemetry(start, end)
    series = []
    if ts and channels:
        idx = [list(targets).index(c) for c in channels]
        mean, mn, mx = mean[:, idx], mn[:, idx], mx[:, idx]
        step = max(1, math.ceil(len(ts) / max_points))
        if step > 1:
            n = (len(ts) // step) * step
            cut = lambda a, f: f(a[:n].reshape(-1, step, a.shape[1]), axis=1)  # noqa: E731
            mean, mn, mx = cut(mean, np.nanmean), cut(mn, np.nanmin), cut(mx, np.nanmax)
            ts = ts[:n:step]
        if normalize:
            mu, sd = means[idx], stds[idx]
            sd = np.where(sd > 0, sd, 1.0)
            mean, mn, mx = (mean - mu) / sd, (mn - mu) / sd, (mx - mu) / sd
        for j, ch in enumerate(channels):
            series.append({"channel": ch, "mean": _clean(mean[:, j]),
                           "min": _clean(mn[:, j]), "max": _clean(mx[:, j])})
    events = store.query(start=start, end=end, limit=500, newest_first=False)
    return {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "normalized": normalize,
        "timestamps": [pd.Timestamp(t).isoformat() for t in ts],
        "series": series,
        "events": [
            {k: e[k] for k in ("id", "start_ts", "end_ts", "severity", "status", "channels")}
            for e in events
        ],
    }
