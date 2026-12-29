"""Knowledge Base manager: upload / delete documents and keep the index fresh.

Rebuilds run in one background thread (the corpus is small: a full rebuild
takes seconds on the laptop CPU), and retrieval keeps using the previous
index until the new one is swapped in.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Optional

from . import build_index, query
from .documents import (UPLOAD_DIR, DocumentError, chunk_document, list_documents, pdf_supported,
                        safe_name)

log = logging.getLogger("esa.rag.kb")

MAX_UPLOAD_BYTES = int(os.environ.get("ESA_KB_MAX_UPLOAD_BYTES", 15 * 1024 * 1024))
# In deployment only an administrator should add documents: set ESA_KB_UPLOADS=0.
UPLOADS_ENABLED = os.environ.get("ESA_KB_UPLOADS", "1") == "1"

_lock = threading.Lock()
_state = {"state": "idle", "error": None, "queued": False}
_thread: Optional[threading.Thread] = None


def _meta() -> dict:
    try:
        return json.loads((build_index.INDEX_DIR / "meta.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def needs_rebuild() -> bool:
    meta = _meta()
    return not (build_index.INDEX_DIR / "faiss.index").exists() or \
        meta.get("fingerprint") != build_index.fingerprint()


def _worker() -> None:
    global _thread
    while True:
        with _lock:
            _state.update(state="building", queued=False, error=None)
        try:
            embedder = query.get_embedder()
            meta = build_index.build(embedder=embedder)
            query.reload()
            log.info("knowledge index rebuilt: %s chunks", meta["n_chunks"])
            with _lock:
                _state["state"] = "ready"
        except Exception as exc:  # keep the old index; report the failure
            log.exception("knowledge index rebuild failed")
            with _lock:
                _state.update(state="error", error=f"{type(exc).__name__}: {exc}")
        with _lock:
            if not _state["queued"]:
                _thread = None
                return


def rebuild_async() -> None:
    """Start a rebuild, or queue one more if a rebuild is already running."""
    global _thread
    with _lock:
        if _thread is not None:
            _state["queued"] = True
            return
        _thread = threading.Thread(target=_worker, name="kb-rebuild", daemon=True)
        _state["state"] = "building"
        _thread.start()


def ensure_fresh() -> None:
    """Called at API start: rebuild if documents changed since the last build."""
    if needs_rebuild():
        rebuild_async()


def wait(timeout: float = 120.0) -> None:
    """Block until no rebuild is running (tests, CLI)."""
    end = time.time() + timeout
    while time.time() < end:
        with _lock:
            if _thread is None:
                return
        time.sleep(0.1)


def status() -> dict:
    meta = _meta()
    with _lock:
        state = dict(_state)
    if state["state"] == "idle":
        state["state"] = "ready" if meta else "missing"
    return {
        **state,
        "n_chunks": meta.get("n_chunks"),
        "built_at": meta.get("built_at"),
        "uploads_enabled": UPLOADS_ENABLED,
        "pdf_supported": pdf_supported(),
        "max_upload_bytes": MAX_UPLOAD_BYTES,
    }


def documents() -> list:
    report = _meta().get("documents", {})
    out = []
    for d in list_documents():
        info = report.get(d.name, {})
        out.append({
            "name": d.name, "title": d.title, "kind": d.kind, "size": d.size,
            "modified": d.modified, "chunks": info.get("chunks"), "error": info.get("error"),
            "indexed": d.name in report,
        })
    return out


def add_upload(filename: str, data: bytes) -> dict:
    """Save an uploaded document (validated by reading it) and reindex."""
    if not UPLOADS_ENABLED:
        raise DocumentError("Document upload is turned off on this server.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise DocumentError(f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    if not data:
        raise DocumentError("File is empty.")
    name = safe_name(filename)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    tmp = UPLOAD_DIR / f".{name}.part"
    tmp.write_bytes(data)
    try:
        from .documents import DocInfo

        probe = DocInfo(name, name, "uploaded", tmp.with_suffix(Path(name).suffix), len(data), 0)
        tmp.replace(probe.path)                       # keep the real suffix for the reader
        n = len(chunk_document(probe))
        if n == 0:
            raise DocumentError(f"{name} contains no text.")
        probe.path.replace(UPLOAD_DIR / name)
    except Exception:
        for p in (tmp, tmp.with_suffix(Path(name).suffix)):
            p.unlink(missing_ok=True)
        raise
    rebuild_async()
    return {"name": name, "chunks": n}


def delete_upload(name: str) -> None:
    if not UPLOADS_ENABLED:
        raise DocumentError("Document upload is turned off on this server.")
    path = UPLOAD_DIR / Path(name).name
    if not path.is_file():
        raise FileNotFoundError(name)
    path.unlink()
    rebuild_async()
