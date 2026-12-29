"""Knowledge Base routes: list, upload and delete documents for the RAG index.

Telemetry is never uploaded; these routes take documents only (PDF, TXT,
Markdown). ESA_KB_UPLOADS=0 turns upload and delete off (deployment: admins
add documents on the server).
"""
from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

router = APIRouter(prefix="/knowledge", tags=["knowledge"])


@router.get("/status")
def kb_status() -> dict:
    """Index state (ready / building / error), chunk count, upload limits."""
    from rag import kb

    return kb.status()


@router.get("/docs")
def kb_docs() -> dict:
    """Built-in and uploaded documents with their chunk counts."""
    from rag import kb

    return {"documents": kb.documents(), "status": kb.status()}


@router.post("/docs")
async def kb_upload(file: UploadFile = File(...)) -> dict:
    """Add a document; the index rebuilds in the background."""
    from rag import kb
    from rag.documents import DocumentError

    data = await file.read(kb.MAX_UPLOAD_BYTES + 1)
    try:
        result = await run_in_threadpool(kb.add_upload, file.filename or "", data)
    except DocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {**result, "status": kb.status()}


@router.delete("/docs/{name}")
def kb_delete(name: str) -> dict:
    """Remove an uploaded document (built-in ones cannot be deleted here)."""
    from rag import kb
    from rag.documents import DocumentError

    try:
        kb.delete_upload(name)
    except DocumentError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="No uploaded document with that name.") from exc
    return {"status": "deleted", "name": name}
