"""Live monitor routes: status, controls and the event list.

The monitor runs in a background thread inside the API process (see
monitor/service.py). These routes only read its state and the SQLite event
store, so they stay fast while the model is scoring.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from api.schemas import MonitorControl

log = logging.getLogger("esa.api.monitor")
router = APIRouter(prefix="/monitor", tags=["monitor"])

_SERVICE = None


def get_service():
    """The process-wide monitor (built on first use)."""
    global _SERVICE
    if _SERVICE is None:
        from monitor.service import build_default_service

        from monitor import access

        _SERVICE = build_default_service()
        access.register(_SERVICE)
    return _SERVICE


def start_monitor_if_configured() -> None:
    import config

    if not config.MONITOR_AUTOSTART:
        log.info("monitor autostart disabled (ESA_MONITOR_AUTOSTART=0)")
        return
    if not config.STREAM_CSV.is_file():
        log.warning("monitor not started: telemetry file missing at %s", config.STREAM_CSV)
        return
    get_service().start()


def stop_monitor() -> None:
    if _SERVICE is not None:
        _SERVICE.stop()


@router.get("/status")
def monitor_status() -> dict:
    """Phase, mission clock, speed, overall status and the ongoing event."""
    return get_service().status()


@router.post("/control")
def monitor_control(body: MonitorControl) -> dict:
    svc = get_service()
    action = body.action.strip().lower()
    try:
        if action == "start":
            svc.start()
        elif action == "pause":
            svc.pause()
        elif action == "resume":
            svc.resume()
        elif action == "speed":
            svc.set_speed(body.speed)
        elif action == "jump":
            if not body.mission_time:
                raise ValueError("jump needs mission_time")
            svc.jump(body.mission_time)
        else:
            raise ValueError(f"unknown action {body.action!r}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return svc.status()


@router.get("/events")
def monitor_events(
    start: Optional[str] = Query(None, description="ISO mission time (inclusive overlap)"),
    end: Optional[str] = Query(None, description="ISO mission time (exclusive)"),
    channel: Optional[str] = None,
    subsystem: Optional[str] = None,
    severity: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = Query(50, ge=1, le=1000),
) -> dict:
    """Events overlapping [start, end), newest first, plus the exact total."""
    store = get_service().store
    try:
        events = store.query(start, end, channel, subsystem, severity, status, limit=limit)
        total = store.count(start, end, channel, subsystem, severity, status)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=f"Bad filter: {exc}") from exc
    return {"total": total, "events": events}


@router.get("/events/{event_id}")
def monitor_event(event_id: int) -> dict:
    ev = get_service().store.get(event_id)
    if ev is None:
        raise HTTPException(status_code=404, detail="Unknown event id.")
    return ev


def _groups(svc):
    from monitor.views import subsystem_channels

    return subsystem_channels(svc.store.subsystem_of, svc.detector.target_channels)


def _mission_ts(svc) -> Optional[pd.Timestamp]:
    if svc.mission_ts is not None:
        return pd.Timestamp(svc.mission_ts)
    saved = svc.store.get_state("cursor_ts")
    return pd.Timestamp(saved) if saved else None


@router.get("/channels")
def monitor_channels() -> dict:
    """Target channels grouped by subsystem (for tiles and the plot picker)."""
    return {"subsystems": [{"subsystem": k, "channels": v} for k, v in _groups(get_service()).items()]}


@router.get("/health")
def monitor_health(hours: float = Query(24.0, gt=0, le=24 * 30)) -> dict:
    """Green / amber / red per subsystem, from events in the last `hours`."""
    from monitor.views import subsystem_health

    svc = get_service()
    return {"subsystems": subsystem_health(svc.store, _groups(svc), _mission_ts(svc), hours=hours)}


@router.get("/telemetry")
def monitor_telemetry(
    channels: str = Query(..., description="Comma-separated target channels"),
    start: Optional[str] = None,
    end: Optional[str] = None,
    hours: float = Query(24.0, gt=0, le=24 * 60),
    normalize: bool = True,
    max_points: int = Query(600, ge=10, le=5000),
) -> dict:
    """Downsampled telemetry for the plot. Default window: the last `hours` of mission time."""
    from monitor.views import telemetry_series

    svc = get_service()
    try:
        end_ts = pd.Timestamp(end) if end else (_mission_ts(svc) or pd.Timestamp.now())
        start_ts = pd.Timestamp(start) if start else end_ts - pd.Timedelta(hours=hours)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=f"Bad time: {exc}") from exc
    det = svc.detector
    tgt = det.tgt_idx
    return telemetry_series(
        svc.store, det.target_channels, det.means[tgt], det.stds[tgt],
        [c.strip() for c in channels.split(",") if c.strip()],
        start_ts, end_ts + pd.Timedelta(seconds=1), normalize=normalize, max_points=max_points,
    )


def _tick(seq: int, epoch: int) -> dict:
    """One live update: status, subsystem tiles and the events changed since `seq`."""
    from monitor.views import subsystem_health

    svc = get_service()
    status = svc.status()
    new_seq, new_epoch, ids, reset = svc.changes_since(seq, epoch)
    events = [] if reset else [e for e in (svc.store.get(i) for i in ids) if e is not None]
    health = subsystem_health(svc.store, _groups(svc), _mission_ts(svc))
    return {"seq": new_seq, "epoch": new_epoch, "reset": reset, "status": status,
            "health": health, "events": events}


@router.get("/stream")
async def monitor_stream(request: Request, interval: float = Query(1.0, ge=0.25, le=10)):
    """Server-sent events: one JSON update per `interval` seconds.

    The first message (and any after a jump) has reset=true: the client should
    reload GET /monitor/events, then apply `events` from later messages by id.
    """
    async def gen():
        seq, epoch = -1, -1
        while not await request.is_disconnected():
            try:
                payload = await run_in_threadpool(_tick, seq, epoch)
                seq, epoch = payload["seq"], payload["epoch"]
                yield f"data: {json.dumps(payload, default=str)}\n\n"
            except Exception as exc:          # keep the stream alive
                log.exception("monitor stream tick failed")
                yield f"data: {json.dumps({'error': str(exc)})}\n\n"
            await asyncio.sleep(interval)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.get("/digests")
def monitor_digests(limit: int = Query(30, ge=1, le=400)) -> dict:
    """Daily digests, newest mission day first (one is written at each mission midnight)."""
    return {"digests": get_service().store.digests(limit)}


@router.get("/coverage")
def monitor_coverage(start: Optional[str] = None, end: Optional[str] = None) -> dict:
    """Mission-time periods the monitor actually watched."""
    return {"coverage": get_service().store.coverage(start, end)}
