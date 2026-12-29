"""Monitor HTTP routes, with a temporary store (the background thread is not started)."""
from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.monitor_routes as routes  # noqa: E402
from monitor.events import EventBuilder, Segment  # noqa: E402
from monitor.service import MonitorService  # noqa: E402
from monitor.store import EventStore  # noqa: E402

T0 = pd.Timestamp("2009-03-14 00:00:00")


def _ts(k):
    return T0 + pd.Timedelta(seconds=30 * k)


class _NoModel:
    window = 250
    target_channels = []

    def load_model(self):
        raise AssertionError("not used")


@pytest.fixture()
def client(tmp_path, monkeypatch):
    store = EventStore(tmp_path / "m.sqlite", subsystem_of={"channel_41": "subsystem_5"})
    b = EventBuilder(gap=20)
    for a, e in [(1000, 1040), (1700, 1720), (5000, 5010)]:
        for ev in b.process([Segment("channel_41", a, e, 2.0, _ts(a), _ts(e))], [], e + 1):
            store.save(ev)
    svc = MonitorService(lambda p: None, _NoModel(), store)
    monkeypatch.setattr(routes, "_SERVICE", svc)
    import config

    monkeypatch.setattr(config, "MONITOR_AUTOSTART", False)
    from rag import kb

    monkeypatch.setattr(kb, "ensure_fresh", lambda: None)   # never reindex the real corpus in tests
    from api.main import app

    return TestClient(app)


def test_events_filter_by_day_and_total(client):
    r = client.get("/monitor/events", params={"start": "2009-03-14", "end": "2009-03-15"})
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 2
    assert [e["start_ts"] for e in body["events"]] == ["2009-03-14 14:10:00", "2009-03-14 08:20:00"]
    assert client.get("/monitor/events", params={"subsystem": "subsystem_5"}).json()["total"] == 3


def test_event_detail_and_404(client):
    first = client.get("/monitor/events", params={"limit": 1}).json()["events"][0]
    detail = client.get(f"/monitor/events/{first['id']}").json()
    assert detail["segments"][0]["channel"] == "channel_41"
    assert client.get("/monitor/events/99999").status_code == 404


def test_status_and_bad_controls(client):
    st = client.get("/monitor/status").json()
    assert st["phase"] == "stopped" and st["events_total"] == 3
    assert client.post("/monitor/control", json={"action": "explode"}).status_code == 400
    assert client.post("/monitor/control", json={"action": "jump"}).status_code == 400
    assert client.post("/monitor/control", json={"action": "speed", "speed": -5}).status_code == 400
    ok = client.post("/monitor/control", json={"action": "speed", "speed": 600})
    assert ok.status_code == 200 and ok.json()["speed"] == 600


def test_digests_route(client):
    from monitor.digest import make_digest

    routes._SERVICE.store.start_coverage(T0)
    routes._SERVICE.store.extend_coverage(1, T0 + pd.Timedelta(days=1))
    make_digest(routes._SERVICE.store, T0)
    r = client.get("/monitor/digests")
    assert r.status_code == 200
    (d,) = r.json()["digests"]
    assert d["day"] == "2009-03-14" and d["n_events"] == 2   # the third starts on the 15th


def test_knowledge_routes_reject_telemetry(client, monkeypatch):
    from rag import kb

    monkeypatch.setattr(kb, "UPLOADS_ENABLED", True)
    r = client.post("/knowledge/docs", files={"file": ("data.csv", b"a,b\n1,2\n", "text/csv")})
    assert r.status_code == 400 and "Unsupported file type" in r.json()["detail"]
    status = client.get("/knowledge/status").json()
    assert {"state", "n_chunks", "uploads_enabled", "pdf_supported"} <= set(status)
    monkeypatch.setattr(kb, "UPLOADS_ENABLED", False)
    r = client.delete("/knowledge/docs/anything.md")
    assert r.status_code == 403
