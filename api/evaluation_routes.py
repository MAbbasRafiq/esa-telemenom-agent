"""Evaluation view: monitor events against ESA ground-truth labels.

Separate from /monitor on purpose: operator screens and the assistant never
see labels. With no labels file (e.g. SUPARCO telemetry) the view reports
``available: false``.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.concurrency import run_in_threadpool

log = logging.getLogger("esa.api.evaluation")
router = APIRouter(prefix="/evaluation", tags=["evaluation"])


def _target_channels() -> list:
    import config

    try:
        table = pd.read_csv(config.CHANNELS_CSV)
        return table.loc[table["Target"].astype(str).str.upper() == "YES", "Channel"].tolist()
    except (OSError, KeyError):
        return []


def _unavailable(reason: str) -> dict:
    return {"available": False, "reason": reason}


def _run(scope: str) -> dict:
    import config
    from evaluation.live import evaluate, lab_reference, load_labels
    from monitor import access

    if not config.EVAL_ENABLED:
        return _unavailable("Evaluation is turned off on this server (ESA_EVAL_ENABLED=0).")
    labels_csv = Path(config.LABELS_CSV)
    if not labels_csv.is_file():
        return _unavailable(
            "No ground-truth labels for this telemetry, so detections cannot be scored. "
            "The live monitor works the same without them.")
    labels = load_labels(labels_csv, config.ANOMALY_TYPES_CSV, _target_channels())
    store = access.store()
    events = store.query(limit=10_000_000, newest_first=False)
    result = evaluate(labels, events, store.all_segments(), store.coverage(), scope=scope)
    result["lab_reference"] = lab_reference(config.LAB_RESULTS_CSV, scope)
    result["labels_file"] = labels_csv.name
    return result


@router.get("")
async def evaluation(scope: str = Query("all", description="all = rare events + anomalies; anomaly = anomalies only")) -> dict:
    """Detected vs labelled anomalies over the mission time the monitor has watched."""
    try:
        return await run_in_threadpool(_run, scope)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
