"""Evaluation view: monitor events scored against ESA labels (event-wise rules)."""
from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from evaluation.live import evaluate, lab_reference, load_labels
from monitor.events import EventBuilder, Segment
from monitor.store import EventStore

T0 = pd.Timestamp("2009-03-14 00:00:00")


def _ts(k):
    return T0 + pd.Timedelta(seconds=30 * k)


def _labels_df(rows):
    df = pd.DataFrame(rows, columns=["ID", "Channel", "StartTime", "EndTime", "Category"])
    df["StartTime"] = pd.to_datetime(df["StartTime"])
    df["EndTime"] = pd.to_datetime(df["EndTime"])
    df["Class"] = "class_1"
    df["Subclass"] = "subclass_1"
    return df


@pytest.fixture()
def store(tmp_path):
    st = EventStore(tmp_path / "m.sqlite", subsystem_of={})
    b = EventBuilder(gap=20)
    # three events: rows 1000-1040 (ch 41), 1100-1110 (ch 41, redundant hit), 5000-5010 (ch 12, false alarm)
    for ch, a, e in [("channel_41", 1000, 1040), ("channel_41", 1100, 1110), ("channel_12", 5000, 5010)]:
        for ev in b.process([Segment(ch, a, e, 2.0, _ts(a), _ts(e))], [], e + 1):
            st.save(ev)
    cid = st.start_coverage(_ts(0))
    st.extend_coverage(cid, _ts(20000))
    yield st
    st.close()


def _run(store, labels, scope="all"):
    events = store.query(limit=1000, newest_first=False)
    return evaluate(labels, events, store.all_segments(), store.coverage(), scope=scope)


def test_detected_missed_pending_and_false_alarms(store):
    labels = _labels_df([
        # hit by events 1 and 2 on the right channel → detected, 1 redundant
        ("id_1", "channel_41", _ts(1020), _ts(1105), "Anomaly"),
        # hit only in time, on a different channel → still detected (ESA rule)
        ("id_2", "channel_99", _ts(1030), _ts(1035), "Rare Event"),
        # nothing overlaps, ended long ago → missed
        ("id_3", "channel_41", _ts(3000), _ts(3100), "Anomaly"),
        # ends after the settle point (watched end minus 45 min) → pending
        ("id_4", "channel_41", _ts(19950), _ts(19990), "Anomaly"),
        # never watched → left out
        ("id_5", "channel_41", _ts(50000), _ts(50100), "Anomaly"),
    ])
    r = _run(store, labels)
    status = {row["id"]: row["status"] for row in r["labels"]}
    assert status == {"id_1": "detected", "id_2": "detected", "id_3": "missed", "id_4": "pending"}
    s = r["summary"]
    assert (s["labels"], s["detected"], s["missed"], s["pending"], s["outside_watched"]) == (4, 2, 1, 1, 1)
    assert s["events"] == 3 and s["false_alarms"] == 1 and s["matched_events"] == 2
    assert s["redundant"] == 1
    assert s["recall"] == pytest.approx(2 / 3)
    assert s["precision"] == pytest.approx(2 / 3)
    assert s["alarming_precision"] == pytest.approx(2 / 3)
    rows = {row["id"]: row for row in r["labels"]}
    assert rows["id_1"]["channel_match"] is True
    assert rows["id_2"]["channel_match"] is False
    assert rows["id_3"]["channel_match"] is None
    # first alarm began 20 rows (600 s) before id_1's labelled start
    assert rows["id_1"]["delay_s"] == pytest.approx(-600)
    assert [fa["channels"] for fa in r["false_alarms"]] == [["channel_12"]]


def test_scope_filters_categories(store):
    labels = _labels_df([
        ("id_1", "channel_12", _ts(5002), _ts(5004), "Rare Event"),
    ])
    assert _run(store, labels, "all")["summary"]["detected"] == 1
    only = _run(store, labels, "anomaly")
    # rare event is out of scope: no labels, and its alarm counts as a false alarm (as in ESA-ADB)
    assert only["summary"]["labels"] == 0
    assert only["summary"]["false_alarms"] == 3
    with pytest.raises(ValueError):
        _run(store, labels, "bogus")


def test_partly_watched(store):
    labels = _labels_df([("id_1", "channel_41", _ts(19000), _ts(21000), "Anomaly")])
    row = _run(store, labels)["labels"][0]
    assert row["partly_watched"] and 0.4 < row["watched_fraction"] < 0.6
    assert row["status"] == "pending"


def test_no_coverage_means_nothing_scored(tmp_path):
    st = EventStore(tmp_path / "e.sqlite")
    labels = _labels_df([("id_1", "channel_41", _ts(10), _ts(20), "Anomaly")])
    r = _run(st, labels)
    assert r["summary"]["labels"] == 0 and r["summary"]["recall"] is None
    st.close()


def test_load_labels_and_lab_reference(tmp_path):
    lab = tmp_path / "labels.csv"
    lab.write_text(
        "ID,Channel,StartTime,EndTime\n"
        "id_1,channel_12,2009-03-14T00:00:00.429Z,2009-03-14T01:00:00.429Z\n"
        "id_1,channel_1,2009-03-14T00:00:00.429Z,2009-03-14T01:00:00.429Z\n")
    types = tmp_path / "types.csv"
    types.write_text("ID,Class,Subclass,Category\nid_1,class_6,subclass_1,Rare Event\n")
    df = load_labels(lab, types, ["channel_12"])
    assert df["Channel"].tolist() == ["channel_12"]
    assert df["Category"].tolist() == ["Rare Event"]
    assert df["StartTime"].iloc[0] == pd.Timestamp("2009-03-14 00:00:00.429")

    import config

    ref = lab_reference(config.LAB_RESULTS_CSV, "all")
    if ref is not None:
        assert (ref["detected"], ref["labels"]) == (88, 91)
    assert lab_reference(tmp_path / "missing.csv", "all") is None


def _client(monkeypatch):
    import config
    from rag import kb

    monkeypatch.setattr(config, "MONITOR_AUTOSTART", False)
    monkeypatch.setattr(kb, "ensure_fresh", lambda: None)   # never reindex the real corpus in tests
    from api.main import app

    return TestClient(app)


def test_route_reports_unavailable_without_labels(tmp_path, monkeypatch):
    import config

    monkeypatch.setattr(config, "LABELS_CSV", tmp_path / "none.csv")
    body = _client(monkeypatch).get("/evaluation").json()
    assert body["available"] is False and "labels" in body["reason"]


def test_route_scores_store(tmp_path, monkeypatch, store):
    import config
    from monitor import access

    lab = tmp_path / "labels.csv"
    lab.write_text("ID,Channel,StartTime,EndTime\n"
                   f"id_1,channel_41,{_ts(1020).isoformat()}Z,{_ts(1030).isoformat()}Z\n")
    types = tmp_path / "types.csv"
    types.write_text("ID,Class,Subclass,Category\nid_1,class_1,subclass_1,Anomaly\n")
    monkeypatch.setattr(config, "LABELS_CSV", lab)
    monkeypatch.setattr(config, "ANOMALY_TYPES_CSV", types)
    monkeypatch.setattr(access, "store", lambda: store)
    client = _client(monkeypatch)
    body = client.get("/evaluation", params={"scope": "anomaly"}).json()
    bad = client.get("/evaluation", params={"scope": "x"})
    assert body["available"] is True
    assert body["summary"]["detected"] == 1 and body["summary"]["events"] == 3
    assert bad.status_code == 400
