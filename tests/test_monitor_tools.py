"""Assistant tools over the event database (no LLM, no model)."""
from __future__ import annotations

import pandas as pd
import pytest

import monitor_tools as mt
from monitor.events import Event, Segment
from monitor.store import EventStore
from verify import check_answer

NOW = pd.Timestamp("2010-06-22 19:47")
SUBS = {"channel_17": "subsystem_6", "channel_64": "subsystem_6", "channel_61": "subsystem_1",
        **{f"channel_{i}": "subsystem_5" for i in range(41, 53)}}


def _add(store: EventStore, start: str, minutes: int, channels, closed=True) -> int:
    a = pd.Timestamp(start)
    b = a + pd.Timedelta(minutes=minutes)
    ev = Event(0, 1, a, b, closed=closed)
    for i, ch in enumerate(channels):
        ev.segments[(ch, i)] = Segment(ch, 0, 1, 5.0 + i, a, b, not closed)
    return store.save(ev)


@pytest.fixture
def store(tmp_path):
    s = EventStore(tmp_path / "m.sqlite", SUBS)
    cov = s.start_coverage(pd.Timestamp("2010-06-20 00:00"))
    s.extend_coverage(cov, NOW)
    _add(s, "2010-06-21 23:30", 60, ["channel_64"])                       # spans midnight
    _add(s, "2010-06-22 04:33", 140, ["channel_17", "channel_64"])        # low
    _add(s, "2010-06-22 08:03", 280, ["channel_64"])                      # medium (long)
    _add(s, "2010-06-22 15:10", 30, [f"channel_{i}" for i in range(41, 53)])  # high
    _add(s, "2010-06-22 19:20", 27, ["channel_61"], closed=False)         # ongoing
    yield s
    s.close()


def test_today_counts_by_start_and_reports_carryover(store):
    out = mt.query_anomalies_text(store, NOW, day="today")
    assert "Period: 2010-06-22 (Tuesday), so far (up to 2010-06-22 19:47)" in out
    assert "Monitored: the whole period (100%)." in out
    assert "Anomalies that started in this period: 4 (high 1, medium 1, low 2)." in out
    assert "Also already in progress when the period began: 1 (#1 from 2010-06-21 23:30)" in out
    assert "Still ongoing now: #5." in out
    assert "| #2 | 2010-06-22 04:33 | 2010-06-22 06:53 | 2 h 20 min | low |" in out


def test_filters_and_relative_periods(store):
    out = mt.query_anomalies_text(store, NOW, day="today", min_severity="medium")
    assert "started in this period: 2 (high 1, medium 1, low 0)" in out
    out = mt.query_anomalies_text(store, NOW, day="today", channel="Ch 17")
    assert "started in this period: 1 " in out and "channel 17" in out
    out = mt.query_anomalies_text(store, NOW, day="yesterday", subsystem="Subsystem 6")
    assert "Period: 2010-06-21 (Monday)." in out
    assert "started in this period: 1 " in out
    out = mt.query_anomalies_text(store, NOW, last_hours=6)
    assert "last 6 hours (2010-06-22 13:47 to 2010-06-22 19:47)" in out
    assert "started in this period: 2 " in out


def test_unmonitored_and_future_periods(store):
    out = mt.query_anomalies_text(store, NOW, day="2010-06-18")
    assert "NONE of this period" in out
    assert "No anomalies were detected" not in out
    out = mt.query_anomalies_text(store, NOW, start="2010-06-19 12:00", end="2010-06-20 12:00")
    assert "only 50% of this period" in out
    out = mt.query_anomalies_text(store, NOW, day="2010-06-25")
    assert "has not been reached by the replay yet" in out
    assert mt.query_anomalies_text(store, None, day="today") == mt.NO_CLOCK


def test_multi_day_period_lists_per_day(store):
    out = mt.query_anomalies_text(store, NOW, start="2010-06-20", end="2010-06-22 23:00")
    assert "Per day: 2010-06-21: 1, 2010-06-22: 4." in out
    assert "(the rest is still in the replay's future)" in out


def test_explain_event_gives_reason_and_segments(store):
    out = mt.explain_event_text(store, NOW, 4)
    assert "high because 12 channels deviated together" in out
    assert "| channel 41 | subsystem 5 | 2010-06-22 15:10 | 2010-06-22 15:40 |" in out
    assert "Previous event: #3" in out and "Next event: #5" in out
    out = mt.explain_event_text(store, NOW, 3)
    assert "medium because it lasted 4 h 40 min" in out
    assert "does not exist" in mt.explain_event_text(store, NOW, 999)


def test_status_and_daily_summary(store):
    out = mt.system_status_text(store, NOW)
    assert "Overall: Minor deviation." in out
    assert "Last 24 hours (2010-06-21 19:47 to 2010-06-22 19:47): 5 anomalies" in out
    out = mt.daily_summary_text(store, NOW, "today")
    assert "Anomalies that started this day: 4 (high 1, medium 1, low 2)." in out
    assert "Previous day (2010-06-21): 1 anomalies" in out
    assert "Longest: #3 at 2010-06-22 08:03, 4 h 40 min." in out
    assert "Most channels: #4 at 2010-06-22 15:10, 12 channels." in out


def test_a_faithful_answer_passes_the_verifier(store):
    obs = mt.query_anomalies_text(store, NOW, day="today")
    good = ("Today (22 Jun 2010, up to 19:47) the monitor detected 4 anomalies: 04:33 (low, 2 h 20 min), "
            "08:03 (medium, 4 h 40 min), 15:10 (high, 12 channels) and 19:20, still ongoing.")
    assert check_answer(good, [obs]) == []
    assert check_answer("Today there were 7 anomalies.", [obs]) == ["7"]


def test_mission_clock_line_reads_saved_cursor(tmp_path, monkeypatch):
    import config
    from monitor import access

    db = tmp_path / "clock.sqlite"
    s = EventStore(db)
    s.set_state(cursor_ts="2010-06-22 19:47:00")
    s.close()
    access.reset_for_tests()
    monkeypatch.setattr(config, "MONITOR_DB", db)
    try:
        line = mt.mission_clock_line()
    finally:
        access.reset_for_tests()
    assert "2010-06-22 19:47 (Tuesday)" in line
    assert "'yesterday' means 2010-06-21" in line
