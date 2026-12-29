"""Turn per-channel Telemanom decisions into events a person can read.

1. ``RunTracker`` follows each channel's consecutive anomalous points across
   threshold windows. A run becomes an alarm segment the way offline does it:
   points ``first..last-1`` are alarmed, single points are dropped.
2. ``EventBuilder`` merges segments on any channel that lie within ``gap`` of
   each other into one event. An event stays ongoing while a run is open or
   until ``gap`` passes with no new alarm.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd

from .threshold import WindowResult, _groups

TsOf = Callable[[int], pd.Timestamp]   # error index → timestamp


@dataclass
class Segment:
    """Alarm on one channel: error indices [start, end) — end is exclusive."""

    channel: str
    start: int
    end: int
    peak: float
    start_ts: pd.Timestamp
    end_ts: pd.Timestamp
    open: bool = False


@dataclass
class _Run:
    start: int
    last: int
    peak: float
    start_ts: pd.Timestamp


class RunTracker:
    """Per-channel open runs of anomalous error indices."""

    def __init__(self, channels: List[str], ts_of: TsOf):
        self.channels = channels
        self.ts_of = ts_of
        self._open: Dict[int, _Run] = {}
        self.frontier = 0          # error indices below this are decided

    def update(self, windows: List[WindowResult]) -> Tuple[List[Segment], List[Segment]]:
        """Returns (segments closed now, segments still open)."""
        closed: List[Segment] = []
        for w in windows:
            for c, anoms in enumerate(w.anomalies):
                scores = w.scores[c] if w.scores else []
                for (a, b), sc in zip(_groups(anoms), scores or [None] * len(anoms)):
                    peak = sc[2] if sc else 0.0
                    run = self._open.get(c)
                    if run is not None and run.last + 1 == a:
                        run.last = b
                        run.peak = max(run.peak, peak)
                        continue
                    if run is not None:
                        self._close(c, closed)
                    self._open[c] = _Run(a, b, peak, self.ts_of(a))
                run = self._open.get(c)
                if run is not None and run.last < w.evaluated_to - 1:
                    self._close(c, closed)
            self.frontier = max(self.frontier, w.evaluated_to)
        still_open = [
            self._segment(c, r, open_=True)
            for c, r in sorted(self._open.items())
            if r.last > r.start
        ]
        return closed, still_open

    def _close(self, c: int, out: List[Segment]) -> None:
        run = self._open.pop(c)
        if run.last > run.start:          # offline drops single points
            out.append(self._segment(c, run, open_=False))

    def _segment(self, c: int, r: _Run, open_: bool) -> Segment:
        return Segment(
            channel=self.channels[c],
            start=r.start,
            end=r.last,
            peak=float(r.peak),
            start_ts=r.start_ts,
            end_ts=self.ts_of(r.last),
            open=open_,
        )


@dataclass
class Event:
    """A group of alarm segments close together in time."""

    start: int
    end: int
    start_ts: pd.Timestamp
    end_ts: pd.Timestamp
    segments: Dict[Tuple[str, int], Segment] = field(default_factory=dict)
    open_channels: set = field(default_factory=set)
    closed: bool = False
    id: Optional[int] = None

    def add(self, seg: Segment) -> None:
        self.segments[(seg.channel, seg.start)] = seg
        if seg.start < self.start:
            self.start, self.start_ts = seg.start, seg.start_ts
        if seg.end > self.end:
            self.end, self.end_ts = seg.end, seg.end_ts

    @property
    def channels(self) -> List[str]:
        return sorted({s.channel for s in self.segments.values()}, key=_channel_key)

    @property
    def peak(self) -> float:
        return max((s.peak for s in self.segments.values()), default=0.0)

    @property
    def duration_s(self) -> float:
        return float((self.end_ts - self.start_ts).total_seconds())


def _channel_key(name: str):
    tail = name.rsplit("_", 1)[-1]
    return (0, int(tail)) if tail.isdigit() else (1, name)


class EventBuilder:
    """Merges segments into events; returns the events that changed."""

    def __init__(self, gap: int, suppress_before: int = 0):
        self.gap = gap                         # in error indices (rows)
        self.suppress_before = suppress_before  # warm-up: ignore earlier alarms
        self.current: Optional[Event] = None

    def process(self, closed: List[Segment], still_open: List[Segment], frontier: int) -> List[Event]:
        changed: List[Event] = []
        closed = [s for s in map(self._clip, closed) if s is not None]
        still_open = [s for s in map(self._clip, still_open) if s is not None]
        for seg in sorted(closed + still_open, key=lambda s: (s.start, s.channel)):
            cur = self.current
            if cur is not None and seg.start <= cur.end + self.gap:
                cur.add(seg)
            else:
                if cur is not None:
                    cur.closed = True
                    cur.open_channels = set()
                    _mark(changed, cur)
                cur = Event(seg.start, seg.end, seg.start_ts, seg.end_ts)
                cur.add(seg)
                self.current = cur
            _mark(changed, cur)

        cur = self.current
        if cur is not None:
            # Open runs that are no longer reported have closed (and were sent
            # in `closed`); drop stale open copies of them.
            live_keys = {(s.channel, s.start) for s in still_open + closed}
            for key, seg in list(cur.segments.items()):
                if seg.open and key not in live_keys:
                    del cur.segments[key]
            cur.open_channels = {s.channel for s in still_open if (s.channel, s.start) in cur.segments}
            if not cur.open_channels and frontier >= cur.end + self.gap:
                cur.closed = True
                self.current = None
                _mark(changed, cur)
        return changed

    def _clip(self, seg: Segment) -> Optional[Segment]:
        if seg.end <= self.suppress_before:
            return None
        if seg.start < self.suppress_before:
            return None if seg.end - self.suppress_before < 1 else Segment(
                seg.channel, self.suppress_before, seg.end, seg.peak,
                seg.start_ts, seg.end_ts, seg.open,
            )
        return seg


def _mark(changed: List[Event], ev: Event) -> None:
    if all(e is not ev for e in changed):
        changed.append(ev)


# -- presentation -------------------------------------------------------------

SEVERITY_LEVELS = ("low", "medium", "high")


HIGH_CHANNELS = 10           # broad deviation across many channels
MEDIUM_CHANNELS = 3
LONG_EVENT_S = 3 * 3600


def severity(peak: float, n_channels: int, duration_s: float) -> str:
    """Severity from how many channels deviate and for how long.

    Calibrated on a two-week Mission1 replay against ESA labels (see
    docs/LIVE_MONITORING.md): labelled anomalies appeared as events on 27–46
    channels, while events on nominal days touched 1–6 channels. Telemanom's
    peak score did not separate the two (medians 9.4 vs 7.8), so it is kept
    for information only.
    """
    if n_channels >= HIGH_CHANNELS:
        return "high"
    if n_channels >= MEDIUM_CHANNELS or duration_s >= LONG_EVENT_S:
        return "medium"
    return "low"


def human_duration(seconds: float) -> str:
    minutes = int(round(seconds / 60.0))
    if minutes < 1:
        return "under a minute"
    if minutes < 60:
        return f"{minutes} min"
    hours, rem = divmod(minutes, 60)
    return f"{hours} h {rem} min" if rem else f"{hours} h"


def summarize(start_ts: pd.Timestamp, duration_s: float, channels: List[str], subsystems: List[str],
              ongoing: bool) -> str:
    """Plain-English one-liner for the anomaly list (no jargon)."""
    n = len(channels)
    where = (
        f"{n} channel{'s' if n != 1 else ''} in {', '.join(s.replace('_', ' ') for s in subsystems)}"
        if subsystems else f"{n} channel{'s' if n != 1 else ''}"
    )
    when = start_ts.strftime("%H:%M")
    if ongoing:
        return f"Since {when}, {where} {'are' if n != 1 else 'is'} behaving differently from the model's prediction (ongoing)."
    return (f"At {when}, {where} behaved differently from the model's prediction "
            f"for {human_duration(duration_s)}.")
