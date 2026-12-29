"""Where readers (the assistant's tools) find the live monitor.

The API registers its running MonitorService here. Without one (CLI runs,
tests) readers fall back to opening the event database read-side, using the
mission clock the monitor saved there.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import pandas as pd

from .store import EventStore

_LOCK = threading.Lock()
_SERVICE = None
_FALLBACK: Optional[EventStore] = None
_FALLBACK_PATH: Optional[Path] = None


def register(service) -> None:
    """Called by the API once its monitor exists."""
    global _SERVICE
    with _LOCK:
        _SERVICE = service


def service():
    return _SERVICE


def store() -> EventStore:
    """The live store, or the database at config.MONITOR_DB."""
    global _FALLBACK, _FALLBACK_PATH
    if _SERVICE is not None:
        return _SERVICE.store
    import config
    from .service import load_subsystems

    path = Path(config.MONITOR_DB)
    with _LOCK:
        if _FALLBACK is None or _FALLBACK_PATH != path:
            _FALLBACK = EventStore(path, load_subsystems(config.CHANNELS_CSV))
            _FALLBACK_PATH = path
        return _FALLBACK


def mission_time() -> Optional[pd.Timestamp]:
    """Current mission time: the running monitor's clock, else the saved cursor."""
    svc = _SERVICE
    if svc is not None and svc.mission_ts is not None:
        return pd.Timestamp(svc.mission_ts)
    saved = store().get_state("cursor_ts")
    return pd.Timestamp(saved) if saved else None


def reset_for_tests() -> None:
    global _SERVICE, _FALLBACK, _FALLBACK_PATH
    with _LOCK:
        _SERVICE = None
        if _FALLBACK is not None:
            _FALLBACK.close()
        _FALLBACK = None
        _FALLBACK_PATH = None
