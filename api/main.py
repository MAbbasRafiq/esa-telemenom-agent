#!/usr/bin/env python3
"""FastAPI entrypoint for the ESA Telemanom agent.

Routes:
  GET  /health
  GET  /sessions             → past chats (sidebar list)
  GET  /sessions/{thread_id} → one chat replayed from checkpoints
  DEL  /sessions/{thread_id} → forget a chat
  POST /agent/run            → sync JSON (curl / scripts)
  POST /agent/jobs           → async JSON (UI): returns job_id immediately
  GET  /agent/jobs/{job_id}  → poll status + result
  GET  /monitor/status       → live monitor phase, mission clock, ongoing event
  POST /monitor/control      → start | pause | resume | speed | jump
  GET  /monitor/events       → detected events (time / channel / subsystem filters)
  GET  /monitor/events/{id}  → one event with its per-channel segments
  GET  /monitor/coverage     → mission-time periods the monitor watched
  GET  /monitor/digests      → daily digests (one per mission midnight)
  GET  /knowledge/docs       → knowledge-base documents; POST uploads one, DELETE removes one
  GET  /knowledge/status     → RAG index state

The live monitor starts with the API (ESA_MONITOR_AUTOSTART=0 to disable).
Telemetry is never uploaded: the assistant answers from the monitor's events.

How to run:

  conda activate esa-agent
  cd ~/ESA_ADB/esa-telemanom-agent
  uvicorn api.main:app --reload --host 127.0.0.1 --port 8100
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# ---------------------------------------------------------------------------
# Import path setup
# ---------------------------------------------------------------------------

API_DIR = Path(__file__).resolve().parent
ROOT = API_DIR.parent
AGENT_DIR = ROOT / "agent"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

import config  # noqa: E402, F401
from llm import run_agent  # noqa: E402
from session import SESSION_STORE  # noqa: E402

from api.evaluation_routes import router as evaluation_router  # noqa: E402
from api.jobs import get_job, submit_agent_job  # noqa: E402
from api.knowledge_routes import router as knowledge_router  # noqa: E402
from api.monitor_routes import router as monitor_router  # noqa: E402
from api.monitor_routes import start_monitor_if_configured, stop_monitor  # noqa: E402
from api.schemas import (  # noqa: E402
    AgentJobRequest,
    AgentRunRequest,
    AgentRunResponse,
    JobAccepted,
    JobStatusResponse,
    SessionDetail,
    SessionInfo,
    SessionTurn,
    ToolStep,
)

app = FastAPI(
    title="ESA Telemanom Agent API",
    description=(
        "Live anomaly monitor plus a LangGraph multi-agent assistant "
        "(Router → Knowledge/Monitor → Verifier) with durable sessions."
    ),
    version="0.6.0",
)

ALLOWED_ORIGINS = [
    "http://localhost:5180",
    "http://127.0.0.1:5180",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(monitor_router)
app.include_router(knowledge_router)
app.include_router(evaluation_router)


@app.on_event("startup")
def _start_monitor() -> None:
    start_monitor_if_configured()
    # Re-index knowledge documents if any were added / changed since the last build.
    from rag import kb

    kb.ensure_fresh()


@app.on_event("shutdown")
def _stop_monitor() -> None:
    stop_monitor()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _result_to_response(result: dict) -> AgentRunResponse:
    """Convert the plain dict from run_agent() into the API response model."""
    tool_steps: list[ToolStep] = []
    for step in result.get("tool_steps", []):
        tool_steps.append(
            ToolStep(
                tool=step.get("tool", ""),
                args=step.get("args", {}),
                observation=step.get("observation", ""),
            )
        )
    return AgentRunResponse(
        provider=result.get("provider", ""),
        model=result.get("model", ""),
        tool_steps=tool_steps,
        final_answer=result.get("final_answer", ""),
        thread_id=result.get("thread_id"),
        routed_to=result.get("routed_to"),
        unverified_claims=list(result.get("unverified_claims") or []),
    )


def _call_agent(question: str, k: int = 5, thread_id: Optional[str] = None,
                model: Optional[str] = None) -> AgentRunResponse:
    """Run the agent synchronously and map errors to HTTPException."""
    tid = (thread_id or "").strip() or SESSION_STORE.new_thread_id()
    try:
        return _result_to_response(run_agent(question, k=k, model=model, thread_id=tid))
    except SystemExit as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc) if str(exc) else "Assistant is not configured (missing API key).",
        ) from exc
    except Exception as exc:
        print("ERROR while running agent:")
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Assistant failed: {type(exc).__name__}: {exc}",
        ) from exc


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health")
def health() -> dict:
    """Simple liveness check for developers / scripts."""
    return {"status": "ok", "service": "esa-telemanom-agent-api"}


def _session_info(session) -> SessionInfo:
    return SessionInfo(
        thread_id=session.thread_id,
        title=session.title,
        created_at=session.created_at,
        updated_at=session.updated_at,
    )


@app.get("/sessions")
def sessions_list() -> dict:
    """Past chats, newest first. Untitled threads (no question yet) are hidden."""
    items = [
        _session_info(session)
        for session in SESSION_STORE.list_sessions()
        if session.title
    ]
    return {"sessions": items}


@app.get("/sessions/{thread_id}", response_model=SessionDetail)
def session_detail(thread_id: str) -> SessionDetail:
    """Reopen a past chat: session info + replayed question/answer turns."""
    from graph import load_thread_turns

    sessions = {s.thread_id: s for s in SESSION_STORE.list_sessions()}
    session = sessions.get(thread_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Unknown chat.")

    turns = [
        SessionTurn(
            question=turn.get("question", ""),
            answer=turn.get("answer", ""),
            tools=list(turn.get("tools") or []),
        )
        for turn in load_thread_turns(thread_id)
    ]
    base = _session_info(session)
    return SessionDetail(**base.model_dump(), turns=turns)


@app.delete("/sessions/{thread_id}")
def session_delete(thread_id: str) -> dict:
    """Forget a chat (session extras + checkpointed history)."""
    from graph import delete_thread

    delete_thread(thread_id)
    return {"status": "deleted", "thread_id": thread_id}


@app.post("/agent/run", response_model=AgentRunResponse)
def agent_run(body: AgentRunRequest) -> AgentRunResponse:
    """JSON entrypoint (sync). For curl / scripts; the UI uses /agent/jobs."""
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question.")

    return _call_agent(question, k=body.k, thread_id=body.thread_id, model=body.model)


@app.post("/agent/jobs", response_model=JobAccepted)
def agent_job_start(body: AgentJobRequest) -> JobAccepted:
    """Queue an agent run and return immediately (UI uses this + poll)."""
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question.")

    tid = (body.thread_id or "").strip() or SESSION_STORE.new_thread_id()
    job = submit_agent_job(question=question, thread_id=tid, k=5)
    return JobAccepted(
        job_id=job.job_id,
        thread_id=job.thread_id,
        status=job.status,
        status_message=job.status_message,
    )


@app.get("/agent/jobs/{job_id}", response_model=JobStatusResponse)
def agent_job_status(job_id: str) -> JobStatusResponse:
    """Poll a background agent job until status is done or error."""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job id.")

    result: Optional[AgentRunResponse] = None
    if job.status == "done" and job.result is not None:
        result = _result_to_response(job.result)

    return JobStatusResponse(
        job_id=job.job_id,
        thread_id=job.thread_id,
        status=job.status,
        status_message=job.status_message,
        progress_steps=list(job.progress_steps),
        created_at=job.created_at,
        updated_at=job.updated_at,
        result=result,
        error=job.error,
    )
