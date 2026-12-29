"""Live monitor plumbing: run tracking, event merging, store, replay source, service."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from config import MODEL_DIR

import monitor.source as source_mod
from monitor.events import EventBuilder, RunTracker, Segment, severity, summarize
from monitor.source import ReplaySource
from monitor.store import EventStore
from monitor.threshold import WindowResult

T0 = pd.Timestamp("2009-03-14 00:00:00")


def ts_of(k: int) -> pd.Timestamp:
    return T0 + pd.Timedelta(seconds=30 * k)


def seg(ch, a, b, peak=1.0, open_=False):
    return Segment(ch, a, b, peak, ts_of(a), ts_of(b), open_)


# -- RunTracker --------------------------------------------------------------

def _win(lo, hi, per_channel):
    return WindowResult(lo, hi, [np.array(x, dtype=np.int64) for x in per_channel],
                        [[(min(x), max(x), 2.0)] if x else [] for x in per_channel])


def test_run_spanning_windows_closes_once_and_drops_single_points():
    tracker = RunTracker(["channel_1", "channel_2"], ts_of)
    closed, still_open = tracker.update([_win(500, 2100, [[2090, 2091, 2092, 2093, 2094, 2095, 2096, 2097, 2098, 2099], [700]])])
    assert closed == []                       # channel_2's single point is dropped
    assert [s.channel for s in still_open] == ["channel_1"]
    closed, still_open = tracker.update([_win(2100, 2170, [[2100, 2101, 2102], []])])
    assert still_open == []
    assert len(closed) == 1
    s = closed[0]
    # offline alarms indices first..last-1 → [2090, 2102)
    assert (s.start, s.end) == (2090, 2102)
    assert s.start_ts == ts_of(2090) and s.end_ts == ts_of(2102)


# -- EventBuilder --------------------------------------------------------------

def test_segments_within_gap_merge_and_event_closes_after_gap():
    b = EventBuilder(gap=20)
    changed = b.process([seg("channel_1", 100, 140)], [], frontier=150)
    assert len(changed) == 1 and not changed[0].closed
    ev = changed[0]
    changed = b.process([seg("channel_7", 155, 170)], [], frontier=175)   # 15 rows later → same event
    assert changed == [ev] and ev.channels == ["channel_1", "channel_7"]
    changed = b.process([], [], frontier=189)
    assert changed == [] and not ev.closed
    changed = b.process([], [], frontier=190)                              # gap passed
    assert changed == [ev] and ev.closed
    assert (ev.start, ev.end) == (100, 170)


def test_far_segment_starts_new_event_and_open_run_keeps_event_ongoing():
    b = EventBuilder(gap=20)
    first = b.process([seg("channel_1", 0, 10)], [], frontier=12)[0]
    changed = b.process([], [seg("channel_2", 100, 130, open_=True)], frontier=131)
    assert first.closed and len(changed) == 2
    second = changed[1]
    assert second.open_channels == {"channel_2"}
    b.process([], [seg("channel_2", 100, 400, open_=True)], frontier=401)
    assert not second.closed and second.end == 400
    b.process([seg("channel_2", 100, 410)], [], frontier=440)
    assert second.closed and second.end == 410 and len(second.segments) == 1


def test_warmup_alarms_are_suppressed_or_clipped():
    b = EventBuilder(gap=20, suppress_before=1000)
    assert b.process([seg("channel_1", 900, 990)], [], frontier=995) == []
    ev = b.process([seg("channel_1", 980, 1030)], [], frontier=1035)[0]
    assert ev.start == 1000


def test_severity_and_summary_are_plain():
    assert severity(9.9, 1, 600) == "low"          # a high score alone is common noise
    assert severity(0.5, 4, 600) == "medium"
    assert severity(0.5, 1, 4 * 3600) == "medium"
    assert severity(0.5, 27, 600) == "high"
    text = summarize(pd.Timestamp("2009-03-14 14:32"), 18 * 60, ["channel_41", "channel_42"], ["subsystem_5"], False)
    assert text == "At 14:32, 2 channels in subsystem 5 behaved differently from the model's prediction for 18 min."


# -- EventStore ---------------------------------------------------------------

def _event(builder, segments, frontier):
    return builder.process(segments, [], frontier)


def test_store_counts_filters_and_updates(tmp_path):
    store = EventStore(tmp_path / "m.sqlite", subsystem_of={"channel_41": "subsystem_5", "channel_12": "subsystem_1"})
    b = EventBuilder(gap=20)
    (e1,) = _event(b, [seg("channel_41", 0, 40, peak=4.0)], 45)
    store.save(e1)
    assert store.get(e1.id)["status"] == "ongoing"
    for ev in _event(b, [seg("channel_12", 2880, 2900)], 2905):   # next day, closes e1
        store.save(ev)
    assert store.count() == 2
    assert store.get(e1.id)["status"] == "closed"

    day1 = (T0, T0 + pd.Timedelta(days=1))
    assert store.count(*day1) == 1
    assert store.count(channel="channel_12") == 1
    assert store.count(subsystem="subsystem_5") == 1
    assert store.query(*day1)[0]["subsystems"] == ["subsystem_5"]
    assert store.get(e1.id)["segments"][0]["channel"] == "channel_41"

    cov = store.start_coverage(T0)
    store.extend_coverage(cov, T0 + pd.Timedelta(hours=5))
    assert store.coverage() == [{"start_ts": "2009-03-14 00:00:00", "end_ts": "2009-03-14 05:00:00"}]
    store.start_coverage(T0 + pd.Timedelta(hours=2))              # jump back trims later coverage
    assert store.coverage()[0]["end_ts"] == "2009-03-14 02:00:00"

    assert store.delete_from(T0 + pd.Timedelta(hours=12)) == 1
    assert store.count() == 1


# -- ReplaySource -------------------------------------------------------------

def test_replay_source_index_seek_and_read(tmp_path, monkeypatch):
    monkeypatch.setattr(source_mod, "BLOCK_ROWS", 7)
    n = 50
    idx = pd.date_range("2007-01-01", periods=n, freq="30s")
    df = pd.DataFrame({"timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"),
                       "a": np.arange(n, dtype=float), "b": -np.arange(n, dtype=float),
                       "is_anomaly_a": 0})
    csv = tmp_path / "t.csv"
    df.to_csv(csv, index=False)

    src = ReplaySource(csv, ["b", "a"], tmp_path)
    assert src.n_rows == n
    assert src.start_ts == idx[0]
    part = src.read(12, 9)
    assert list(part.columns) == ["b", "a"]
    assert part["a"].tolist() == list(range(12, 21))
    assert part.index[0] == idx[12]
    assert src.read(45, 100)["a"].tolist() == list(range(45, 50))
    assert src.row_for_timestamp(idx[33]) == 33
    assert src.row_for_timestamp(idx[33] + pd.Timedelta(seconds=10)) == 34
    # cached index is reused
    assert ReplaySource(csv, ["a"], tmp_path).n_rows == n


# -- MonitorService (real model on the demo slice) -------------------------------

def test_service_runs_demo_slice_to_the_end(tmp_path, demo_sample_csv, model_pack_ok):
    if not model_pack_ok:
        pytest.skip("model pack missing")
    from monitor.detector import OnlineTelemanom
    from monitor.service import MonitorService

    det = OnlineTelemanom(MODEL_DIR)
    store = EventStore(tmp_path / "m.sqlite")
    svc = MonitorService(lambda p: ReplaySource(demo_sample_csv, det.input_channels, tmp_path),
                         det, store, speed=None, start_ts="2007-01-12 11:32:00")
    svc.start()
    deadline = time.monotonic() + 600
    while svc.status()["phase"] not in ("finished", "error") and time.monotonic() < deadline:
        time.sleep(0.5)
    st = svc.status()
    svc.stop()
    assert st["phase"] == "finished", st
    assert st["mission_time"].startswith("2007-01-13T12:31:30")
    assert store.get_state("cursor_ts") == "2007-01-13 12:31:30"
    cov = store.coverage()
    assert len(cov) == 1 and cov[0]["end_ts"] == "2007-01-13 12:31:30"
    # 5-minute telemetry buckets for the plot, aligned to whole rows
    ts, mean, mn, mx = store.telemetry(pd.Timestamp("2007-01-12"), pd.Timestamp("2007-01-14"))
    assert len(ts) == 300 and mean.shape == (300, len(det.target_channels))
    assert ts[0] == "2007-01-12 11:32:00" and ts[1] == "2007-01-12 11:37:00"
    assert np.all(mn <= mean + 1e-4) and np.all(mean <= mx + 1e-4)
    assert svc.epoch == 1
    # Only ~1 h was monitored after warm-up, no mission midnight: no digest yet.
    assert store.digests() == [] and st["latest_digest"] is None


# -- Dashboard read side ---------------------------------------------------------

def test_subsystem_health_colours(tmp_path):
    from monitor.views import subsystem_health

    store = EventStore(tmp_path / "m.sqlite",
                       subsystem_of={"channel_41": "subsystem_5", "channel_12": "subsystem_6", "channel_61": "subsystem_1"})
    groups = {"subsystem_1": ["channel_61"], "subsystem_5": ["channel_41"], "subsystem_6": ["channel_12"]}
    b = EventBuilder(gap=20)
    # closed medium event on subsystem_5 (3 h long) two hours before "now"
    for ev in b.process([seg("channel_41", 0, 360)], [], 400):
        store.save(ev)
    # ongoing low event on subsystem_6
    for ev in b.process([], [seg("channel_12", 600, 640, open_=True)], 641):
        store.save(ev)
    now = ts_of(641)
    tiles = {t["subsystem"]: t for t in subsystem_health(store, groups, now)}
    assert tiles["subsystem_5"]["state"] == "amber" and tiles["subsystem_5"]["events_24h"] == 1
    assert tiles["subsystem_6"]["state"] == "amber" and tiles["subsystem_6"]["ongoing_event_id"]
    assert tiles["subsystem_1"]["state"] == "green" and tiles["subsystem_1"]["events_24h"] == 0
    assert subsystem_health(store, groups, None)[0]["state"] == "green"


def test_telemetry_series_normalises_and_downsamples(tmp_path):
    from monitor.views import telemetry_series

    store = EventStore(tmp_path / "m.sqlite")
    n = 100
    ts = [T0 + pd.Timedelta(minutes=5 * i) for i in range(n)]
    mean = np.stack([np.full(n, 12.0), np.arange(n, dtype=float)], axis=1)
    store.save_telemetry(ts, mean, mean - 1, mean + 1)
    out = telemetry_series(store, ["channel_1", "channel_2"], np.array([10.0, 0.0]), np.array([2.0, 1.0]),
                           ["channel_1", "nope"], T0, T0 + pd.Timedelta(days=1), max_points=25)
    assert len(out["timestamps"]) == 25 and out["timestamps"][1] == (T0 + pd.Timedelta(minutes=20)).isoformat()
    (s,) = out["series"]
    assert s["channel"] == "channel_1" and s["mean"][0] == 1.0 and s["min"][0] == 0.5 and s["max"][0] == 1.5
    raw = telemetry_series(store, ["channel_1", "channel_2"], np.zeros(2), np.ones(2), ["channel_2"],
                           T0, T0 + pd.Timedelta(hours=1), normalize=False)
    assert raw["series"][0]["mean"] == [float(i) for i in range(12)]


def test_change_feed_reports_new_events_and_resets_on_jump(tmp_path):
    from monitor.service import MonitorService

    class Det:
        target_channels = ["channel_1"]

    svc = MonitorService(lambda p: None, Det(), EventStore(tmp_path / "m.sqlite"))
    seq, epoch, ids, reset = svc.changes_since(-1, -1)
    assert reset and seq == 0
    svc._changes.extend([(1, 7), (2, 8), (3, 7)])
    svc.seq = 3
    assert svc.changes_since(0, epoch) == (3, epoch, [7, 8], False)
    assert svc.changes_since(3, epoch)[2] == []
    svc.epoch += 1
    assert svc.changes_since(3, epoch)[3] is True
