"""Background live monitor: replay → online Telemanom → events → SQLite.

One thread reads telemetry at the chosen speed, scores it, and saves events
as they open, grow and close. Controls (pause, speed, jump to date) are
thread-safe and take effect on the next loop.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd

from .detector import OnlineTelemanom
from .digest import make_digest
from .events import EventBuilder, RunTracker
from .source import ReplaySource
from .store import EventStore

log = logging.getLogger("esa.monitor")

CHUNK_MAX = 1440            # rows per step at top speed (half a mission-day)
WARM_ROWS = 2880            # history replayed silently before a start/jump
TS_RING = 12000             # recent row timestamps kept for index → time
BUCKET_ROWS = 10            # stored telemetry resolution: 10 rows = 5 minutes
# Points are decided up to 70 rows (35 min) after they arrive and alarms join events
# within 10 min, so a day's digest waits this long past midnight.
DIGEST_DELAY = pd.Timedelta(minutes=45)


def load_subsystems(channels_csv: Path) -> Dict[str, str]:
    if not Path(channels_csv).is_file():
        return {}
    table = pd.read_csv(channels_csv)
    return dict(zip(table["Channel"], table["Subsystem"]))


class MonitorService:
    def __init__(
        self,
        source_factory: Callable[[Callable[[str], None]], ReplaySource],
        detector: OnlineTelemanom,
        store: EventStore,
        speed: Optional[float] = 2880.0,
        start_ts: Optional[str] = None,
        gap_minutes: float = 10.0,
    ):
        self._source_factory = source_factory
        self.source: Optional[ReplaySource] = None
        self.detector = detector
        self.store = store
        self._gap_minutes = gap_minutes
        self._start_ts = start_ts or None

        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._paused = False
        self._speed = speed             # None = as fast as possible
        self._pending_jump: Optional[pd.Timestamp] = None

        self.phase = "stopped"
        self.message = ""
        self.error: Optional[str] = None
        self.mission_ts: Optional[pd.Timestamp] = None
        self._cursor = 0
        self._target = 0
        self._warm_from = 0
        self._rate_rows_s = 0.0
        self._coverage_id: Optional[int] = None
        self._digest_day: Optional[pd.Timestamp] = None   # mission day the next digest is for
        self.latest_digest: Optional[dict] = None

        # Change feed for live clients: every saved event bumps `seq`; a seek
        # (jump / resume) bumps `epoch` so clients reload the whole list.
        self.seq = 0
        self.epoch = 0
        self._changes: deque = deque(maxlen=5000)
        self._bucket_vals = np.empty((0, len(detector.target_channels)), dtype=np.float32)
        self._bucket_ts = np.empty(0, dtype="datetime64[ns]")
        self._bucket_start = 0

    # -- controls -----------------------------------------------------------

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                self._paused = False
                return
            self._stop.clear()
            self._paused = False
            self.error = None
            self._thread = threading.Thread(target=self._run, name="esa-monitor", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)
        self.phase = "stopped"

    def pause(self) -> None:
        with self._lock:
            self._paused = True

    def resume(self) -> None:
        with self._lock:
            self._paused = False
        if not (self._thread and self._thread.is_alive()):
            self.start()

    def set_speed(self, speed: Optional[float]) -> None:
        if speed is not None and speed <= 0:
            raise ValueError("speed must be positive (or None for maximum)")
        with self._lock:
            self._speed = speed

    def jump(self, ts) -> None:
        ts = pd.Timestamp(ts)
        with self._lock:
            self._pending_jump = ts
        if not (self._thread and self._thread.is_alive()):
            self._start_ts = str(ts)
            self.start()

    def status(self) -> dict:
        src = self.source
        warm_total = max(1, self._target - self._warm_from)
        warming = self.phase == "warming_up"
        current = None
        with self._lock:
            speed, paused = self._speed, self._paused
        try:
            ongoing = self.store.query(status="ongoing", limit=1)
            current = ongoing[0] if ongoing else None
            total = self.store.count()
        except Exception:
            total = None
        return {
            "phase": "paused" if paused and self.phase in ("running", "warming_up") else self.phase,
            "message": self.message,
            "error": self.error,
            "mission_time": self.mission_ts.isoformat() if self.mission_ts is not None else None,
            "speed": speed,
            "achieved_speed": round(self._rate_rows_s * self._period_s(), 1) if self._rate_rows_s else None,
            "warmup_progress": round(min(1.0, (self._cursor - self._warm_from) / warm_total), 3) if warming else None,
            "cursor_row": self._cursor,
            "total_rows": src.n_rows if src else None,
            "data_start": src.start_ts.isoformat() if src else None,
            "status_level": status_level(current),
            "current_event": current,
            "events_total": total,
            "latest_digest": self.latest_digest,
        }

    def changes_since(self, seq: int, epoch: int):
        """(current seq, current epoch, changed event ids, reset?) for live clients."""
        with self._lock:
            cur_seq, cur_epoch = self.seq, self.epoch
            if epoch != cur_epoch or (self._changes and seq < self._changes[0][0] - 1):
                return cur_seq, cur_epoch, [], True
            ids = list(dict.fromkeys(eid for s, eid in self._changes if s > seq))
        return cur_seq, cur_epoch, ids, False

    # -- loop -----------------------------------------------------------------

    def _period_s(self) -> float:
        return 30.0

    def _run(self) -> None:
        try:
            if self.source is None:
                self.phase = "indexing"
                self.source = self._source_factory(self._set_message)
            self.phase = "loading_model"
            self._set_message("Loading the Telemanom model…")
            self.detector.load_model()

            self.store.close_ongoing()
            resume = self._start_ts or self.store.get_state("cursor_ts") or str(self.source.start_ts)
            self._start_ts = None
            self._seek(pd.Timestamp(resume))
            self._loop()
        except Exception as exc:          # surfaced in status; the API keeps running
            log.exception("monitor failed")
            self.error = f"{type(exc).__name__}: {exc}"
            self.phase = "error"

    def _set_message(self, msg: str) -> None:
        self.message = msg

    def _seek(self, ts: pd.Timestamp) -> None:
        """Restart detection so that alarms count from ``ts`` onwards."""
        src = self.source
        target = src.row_for_timestamp(ts)
        self._warm_from = max(0, target - WARM_ROWS)
        # Near the file start there is no history to replay, so detection
        # begins once one mission-day has been seen.
        self._target = max(target, min(WARM_ROWS, src.n_rows))
        self._cursor = self._warm_from
        self.detector.reset()
        self._ts = np.empty(0, dtype="datetime64[ns]")
        self._ts_base = self._warm_from
        win = self.detector.window
        self.tracker = RunTracker(self.detector.target_channels, self._ts_of)
        gap_rows = max(1, int(round(self._gap_minutes * 60.0 / self._period_s())))
        self.builder = EventBuilder(gap=gap_rows, suppress_before=self._target - self._warm_from - win)
        self.store.close_ongoing()
        start_ts = src.read(self._target, 1).index
        if len(start_ts):
            self.store.delete_from(start_ts[0])
            self._coverage_id = self.store.start_coverage(start_ts[0])
            # The clock shows the requested time while the preceding day replays silently.
            self.mission_ts = start_ts[0]
            self._digest_day = start_ts[0].normalize()
        recent = self.store.digests(1)
        self.latest_digest = recent[0] if recent else None
        # Telemetry buckets are aligned to absolute rows; skip a partial first one.
        self._bucket_start = -(-self._warm_from // BUCKET_ROWS) * BUCKET_ROWS
        self._bucket_vals = self._bucket_vals[:0]
        self._bucket_ts = self._bucket_ts[:0]
        with self._lock:
            self.epoch += 1
        self.phase = "warming_up" if self._cursor < self._target else "running"
        self._set_message("Warming up on the preceding mission-day…")
        log.info("monitor seek to %s (row %d, warm from %d)", ts, target, self._warm_from)

    def _ts_of(self, k: int) -> pd.Timestamp:
        row = self._warm_from + k + self.detector.window - self._ts_base
        return pd.Timestamp(self._ts[row])

    def _loop(self) -> None:
        budget = 0.0
        last = time.monotonic()
        while not self._stop.is_set():
            with self._lock:
                jump, self._pending_jump = self._pending_jump, None
                paused, speed = self._paused, self._speed
            if jump is not None:
                self._seek(jump)
                budget, last = 0.0, time.monotonic()
            if paused:
                time.sleep(0.2)
                last = time.monotonic()
                continue
            if self._cursor >= self.source.n_rows:
                self.phase = "finished"
                self._set_message("Reached the end of the telemetry file.")
                time.sleep(0.5)
                continue

            warming = self._cursor < self._target
            now = time.monotonic()
            if warming or speed is None:
                n = CHUNK_MAX if not warming else min(CHUNK_MAX, self._target - self._cursor)
            else:
                budget = min(budget + (now - last) * speed / self._period_s(), 2 * CHUNK_MAX)
                last = now
                n = min(int(budget), CHUNK_MAX)
                if n == 0:
                    time.sleep(min(0.25, max(0.02, (1.0 - budget) * self._period_s() / speed)))
                    continue
                budget -= n

            t0 = time.monotonic()
            frame = self.source.read(self._cursor, n)
            if frame.empty:
                self._cursor = self.source.n_rows
                continue
            self._push(frame)
            dt = max(1e-6, time.monotonic() - t0)
            self._rate_rows_s = len(frame) / dt if not self._rate_rows_s else (
                0.7 * self._rate_rows_s + 0.3 * len(frame) / dt)
            if speed is None or warming:
                last = time.monotonic()

    def _push(self, frame: pd.DataFrame) -> None:
        self._ts = np.concatenate((self._ts, frame.index.values))
        if len(self._ts) > TS_RING:
            drop = len(self._ts) - TS_RING
            self._ts = self._ts[drop:]
            self._ts_base += drop

        upd = self.detector.push(frame.to_numpy(dtype=np.float32))
        closed, still_open = self.tracker.update(upd.windows)
        for ev in self.builder.process(closed, still_open, self.tracker.frontier):
            self.store.save(ev)
            with self._lock:
                self.seq += 1
                self._changes.append((self.seq, ev.id))

        self._store_buckets(frame)
        self._cursor += len(frame)
        if self._cursor >= self._target:
            self.mission_ts = frame.index[-1]
            if self.phase == "warming_up":
                self.phase = "running"
                self._set_message("")
            self.store.set_state(cursor_ts=str(self.mission_ts))
            if self._coverage_id is not None:
                self.store.extend_coverage(self._coverage_id, self.mission_ts)
            self._maybe_digest()      # after coverage, so the day reads as fully watched


    def _maybe_digest(self) -> None:
        """After each mission midnight, write the digest of the day that just ended."""
        today = self.mission_ts.normalize()
        if self._digest_day is None:
            self._digest_day = today
            return
        while self._digest_day + pd.Timedelta(days=1) + DIGEST_DELAY <= self.mission_ts:
            # Events are counted on the day they started; wait until the day's last one
            # has closed, so the digest's durations are final.
            nxt = self._digest_day + pd.Timedelta(days=1)
            if any(pd.Timestamp(e["start_ts"]) < nxt for e in self.store.query(status="ongoing", limit=50)):
                return
            record = make_digest(self.store, self._digest_day)
            if record is not None:
                self.latest_digest = record
            self._digest_day += pd.Timedelta(days=1)

    def _store_buckets(self, frame: pd.DataFrame) -> None:
        """Downsample target channels to 5-minute mean/min/max for plots."""
        vals = frame.to_numpy(dtype=np.float32)[:, self.detector.tgt_idx]
        ts = frame.index.values
        first_abs = self._cursor
        if first_abs < self._bucket_start:          # rows before the first boundary
            skip = min(len(vals), self._bucket_start - first_abs)
            vals, ts, first_abs = vals[skip:], ts[skip:], first_abs + skip
        if len(vals) == 0:
            return
        if len(self._bucket_vals) == 0:
            self._bucket_start = first_abs
        buf = np.concatenate((self._bucket_vals, vals))
        buf_ts = np.concatenate((self._bucket_ts, ts))
        n_full = (len(buf) // BUCKET_ROWS) * BUCKET_ROWS
        if n_full:
            blocks = buf[:n_full].reshape(-1, BUCKET_ROWS, buf.shape[1])
            self.store.save_telemetry(
                [pd.Timestamp(t) for t in buf_ts[:n_full:BUCKET_ROWS]],
                np.nanmean(blocks, axis=1), np.nanmin(blocks, axis=1), np.nanmax(blocks, axis=1))
        self._bucket_vals = buf[n_full:]
        self._bucket_ts = buf_ts[n_full:]
        self._bucket_start += n_full


def status_level(current: Optional[dict]) -> str:
    """nominal | warning | anomaly, from the ongoing event (if any)."""
    if not current:
        return "nominal"
    return "warning" if current.get("severity") == "low" else "anomaly"


def build_default_service() -> MonitorService:
    """Monitor wired to the project config (used by the API and the CLI)."""
    import config
    from config import (CHANNELS_CSV, DATA_DIR, EVENT_GAP_MINUTES, MODEL_DIR, MONITOR_DB,
                        MONITOR_SPEED, MONITOR_START, STREAM_CSV)

    detector = OnlineTelemanom(MODEL_DIR)
    store = EventStore(MONITOR_DB, subsystem_of=load_subsystems(CHANNELS_CSV))

    def make_source(progress):
        return ReplaySource(STREAM_CSV, detector.input_channels, DATA_DIR, progress=progress)

    return MonitorService(
        make_source, detector, store,
        speed=MONITOR_SPEED or None,
        start_ts=MONITOR_START or None,
        gap_minutes=EVENT_GAP_MINUTES,
    )
