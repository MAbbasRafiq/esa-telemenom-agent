"""Phase 4: daily digests, knowledge-base documents, table lookups (no LLM)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from monitor.digest import day_stats, digest_text, make_digest
from monitor.events import Event, Segment
from monitor.store import EventStore

SUBS = {"channel_17": "subsystem_6", "channel_64": "subsystem_6", "channel_61": "subsystem_1"}


def _add(store, start, minutes, channels):
    a = pd.Timestamp(start)
    b = a + pd.Timedelta(minutes=minutes)
    ev = Event(0, 1, a, b, closed=True)
    for i, ch in enumerate(channels):
        ev.segments[(ch, i)] = Segment(ch, 0, 1, 5.0, a, b, False)
    return store.save(ev)


@pytest.fixture
def store(tmp_path):
    s = EventStore(tmp_path / "m.sqlite", SUBS)
    cov = s.start_coverage(pd.Timestamp("2010-06-21 12:00"))
    s.extend_coverage(cov, pd.Timestamp("2010-06-23 06:00"))
    _add(s, "2010-06-21 23:30", 60, ["channel_64"])
    _add(s, "2010-06-22 04:33", 140, ["channel_17", "channel_64"])
    _add(s, "2010-06-22 08:03", 280, ["channel_64"])
    yield s
    s.close()


# -- digests ----------------------------------------------------------------------------


def test_digest_counts_by_start_and_reports_partial_days(store):
    d = make_digest(store, pd.Timestamp("2010-06-22 15:00"))
    assert d["day"] == "2010-06-22" and d["n_events"] == 2 and d["medium"] == 1 and d["low"] == 1
    assert d["text"] == ("Tuesday 22 June 2010: 2 anomalies (1 medium, 1 low). Longest 4 h 40 min from 08:03 "
                         "in subsystem 6. Medium or high at 08:03. Most involved: subsystem 6 (2 of 2).")
    first = make_digest(store, pd.Timestamp("2010-06-21"))
    assert first["coverage"] == 0.5 and "Monitored 50% of the day." in first["text"]
    assert make_digest(store, pd.Timestamp("2010-06-19")) is None          # never watched
    assert [x["day"] for x in store.digests()] == ["2010-06-22", "2010-06-21"]


def test_quiet_day_and_jump_back_drops_digests(store):
    quiet = day_stats(store, pd.Timestamp("2010-06-23"), pd.Timestamp("2010-06-23 06:00"))
    assert digest_text(pd.Timestamp("2010-06-23"), quiet).endswith("No anomalies detected.")
    make_digest(store, pd.Timestamp("2010-06-21"))
    make_digest(store, pd.Timestamp("2010-06-22"))
    store.delete_from(pd.Timestamp("2010-06-22 10:00"))     # replay jumped back into the 22nd
    assert [x["day"] for x in store.digests()] == ["2010-06-21"]


def test_agent_daily_summary_matches_digest(store):
    import monitor_tools as mt

    now = pd.Timestamp("2010-06-23 06:00")
    out = mt.daily_summary_text(store, now, "yesterday")
    d = make_digest(store, pd.Timestamp("2010-06-22"))
    assert f"Anomalies that started this day: {d['n_events']} " in out
    assert "Longest: #3 at 2010-06-22 08:03, 4 h 40 min." in out


def test_service_writes_digest_when_mission_clock_passes_midnight(store):
    from monitor.service import MonitorService

    class _Det:
        target_channels = []

    svc = MonitorService(lambda p: None, _Det(), store)
    svc.mission_ts = pd.Timestamp("2010-06-21 23:59:30")
    svc._maybe_digest()                                   # first call sets the day
    assert store.digests() == []
    svc.mission_ts = pd.Timestamp("2010-06-23 00:30")     # detection may still add late-evening alarms
    svc._maybe_digest()
    assert [d["day"] for d in store.digests()] == ["2010-06-21"]
    svc.mission_ts = pd.Timestamp("2010-06-23 00:45")     # 45 min past midnight: the 22nd is final
    svc._maybe_digest()
    assert [d["day"] for d in store.digests()] == ["2010-06-22", "2010-06-21"]
    assert svc.status()["latest_digest"]["day"] == "2010-06-22"


def test_digest_waits_for_the_days_last_event_to_close(store):
    from monitor.service import MonitorService

    class _Det:
        target_channels = []

    a = pd.Timestamp("2010-06-22 23:30")
    late = Event(0, 1, a, a + pd.Timedelta(minutes=20), closed=False)
    late.segments[("channel_61", 0)] = Segment("channel_61", 0, 1, 5.0, a, late.end_ts, True)
    store.save(late)
    svc = MonitorService(lambda p: None, _Det(), store)
    svc._digest_day = pd.Timestamp("2010-06-22")
    svc.mission_ts = pd.Timestamp("2010-06-23 00:50")
    svc._maybe_digest()
    assert store.digests() == []                      # #4 is still growing
    late.closed = True
    late.end_ts = pd.Timestamp("2010-06-23 00:40")
    store.save(late)
    svc.mission_ts = pd.Timestamp("2010-06-23 01:00")
    svc._maybe_digest()
    (d,) = store.digests()
    assert d["day"] == "2010-06-22" and d["n_events"] == 3


# -- knowledge-base documents --------------------------------------------------------------


class _FakeEmbedder:
    """Deterministic bag-of-words vectors: fast and good enough to test retrieval."""

    def encode(self, texts, convert_to_numpy=True, batch_size=32, **_):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, hash(w.strip(".,:;")) % 64] += 1.0
        return out + 1e-3


@pytest.fixture
def kb_dirs(tmp_path, monkeypatch):
    from rag import build_index, documents, kb, query

    builtin, uploads, index = tmp_path / "docs", tmp_path / "up", tmp_path / "index"
    builtin.mkdir()
    (builtin / "guide.md").write_text(
        "# Operator guide\n\n## Severity\n\nHigh means ten or more channels deviated together.\n\n"
        "## Digest\n\nA digest is written at each mission midnight.\n", encoding="utf-8")
    for mod in (documents, build_index):
        monkeypatch.setattr(mod, "BUILTIN_DIR", builtin, raising=False)
    monkeypatch.setattr(documents, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(kb, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(build_index, "INDEX_DIR", index)
    monkeypatch.setattr(query, "INDEX_DIR", index)
    fake = _FakeEmbedder()
    monkeypatch.setattr(query, "get_embedder", lambda: fake)
    monkeypatch.setattr(kb, "UPLOADS_ENABLED", True)
    query.reload()
    yield builtin, uploads
    kb.wait()
    query.reload()


def test_markdown_chunks_keep_title_and_section(kb_dirs):
    from rag.documents import chunk_document, list_documents

    (doc,) = list_documents()
    assert doc.title == "Operator guide" and doc.kind == "builtin"
    chunks = chunk_document(doc)
    assert [c["where"] for c in chunks] == ['section "Severity"', 'section "Digest"']
    assert chunks[0]["text"].startswith("Operator guide — Severity: High means ten")


def test_long_text_is_packed_with_overlap(tmp_path):
    from rag.documents import CHUNK_CHARS, DocInfo, chunk_document

    p = tmp_path / "long.txt"
    p.write_text("\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(30)), encoding="utf-8")
    chunks = chunk_document(DocInfo(p.name, "Long", "uploaded", p, p.stat().st_size, 0))
    assert len(chunks) > 5
    assert all(len(c["text"]) < CHUNK_CHARS * 1.7 for c in chunks)


def test_upload_reindex_retrieve_and_delete(kb_dirs):
    from rag import kb, query
    from rag.documents import DocumentError

    res = kb.add_upload("Safe Mode Procedure!.md",
                        b"# Safe mode procedure\n\nIf the battery voltage drops, switch the payload off first.\n")
    assert res == {"name": "Safe_Mode_Procedure.md", "chunks": 1}
    kb.wait()
    assert kb.status()["state"] == "ready"
    docs = {d["name"]: d for d in kb.documents()}
    assert docs["Safe_Mode_Procedure.md"]["kind"] == "uploaded" and docs["Safe_Mode_Procedure.md"]["chunks"] == 1
    hits = query.retrieve("battery voltage payload switch off", k=1)
    assert hits[0][1]["source"] == "Safe mode procedure"
    assert not kb.needs_rebuild()

    with pytest.raises(DocumentError, match="Unsupported file type"):
        kb.add_upload("telemetry.csv", b"a,b\n1,2\n")
    with pytest.raises(DocumentError, match="empty"):
        kb.add_upload("empty.md", b"")
    with pytest.raises(FileNotFoundError):
        kb.delete_upload("guide.md")                 # built-in documents are not deletable
    kb.delete_upload("Safe_Mode_Procedure.md")
    kb.wait()
    assert "Safe_Mode_Procedure.md" not in {d["name"] for d in kb.documents()}


def test_pdf_without_pypdf_is_reported_not_fatal(kb_dirs, monkeypatch):
    from rag import build_index, documents

    builtin, _ = kb_dirs
    (builtin / "paper.pdf").write_bytes(b"%PDF-1.4 not really")
    if documents.pdf_supported():
        pytest.skip("pypdf installed")
    chunks, report = build_index.load_all_chunks()
    assert "pypdf" in report["paper.pdf"]["error"]
    assert report["guide.md"] == {"chunks": 2}


def test_retrieve_output_names_the_source(kb_dirs):
    import tools
    from rag import kb

    kb.rebuild_async()
    kb.wait()
    out = tools.tool_retrieve_knowledge("digest mission midnight", k=1)
    assert out.startswith('[1] score=') and 'source="Operator guide", section "Digest"' in out


# -- lookups ---------------------------------------------------------------------------------


def test_channel_lookup_is_exact():
    import lookup_tools as lt

    out = lt.lookup_channels_text(subsystem="Subsystem 6")
    assert "Matching channels: 42 (42 monitored targets)." in out
    assert "| channel_17 | subsystem_6 |" in out
    assert "| subsystem_5 | 6 | 6 |" in lt.lookup_channels_text()
    assert "Matching channels: 0" in lt.lookup_channels_text(channel="999")


def test_anomaly_type_lookup():
    import lookup_tools as lt

    assert "Category: Anomaly 118, Rare Event 78, Communication Gap 4" in lt.lookup_anomaly_types_text()
    assert "| id_145 | class_22 |" in lt.lookup_anomaly_types_text(anomaly_id="145")


def test_knowledge_specialist_owns_lookup_tools():
    import multi_agent
    from lc_tools import KNOWLEDGE_TOOL_NAMES

    assert set(KNOWLEDGE_TOOL_NAMES) == {"retrieve_knowledge", "lookup_channels", "lookup_anomaly_types"}
    assert "Source:" in multi_agent.KNOWLEDGE_RULES
    assert multi_agent.heuristic_route("Which channels belong to subsystem 6?") == "knowledge"
