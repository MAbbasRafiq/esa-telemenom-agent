"""Shared paths and environment setup for the agent package.

Import this module first (before rag / scoring) so:
  - the project root is on sys.path
  - transformers prefers PyTorch (avoids TensorFlow clash)
  - .env keys are loaded into os.environ
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# This folder (agent/) and the project root
AGENT_DIR = Path(__file__).resolve().parent
ROOT = AGENT_DIR.parent
MODEL_DIR = ROOT / "model"
DEFAULT_OUT = AGENT_DIR / "out"
MAX_RETRIEVE_K = 8

# Durable runtime state (checkpoints + session CSV hints + run log)
DATA_DIR = ROOT / "data"
CHECKPOINT_DB = DATA_DIR / "langgraph_checkpoints.sqlite"
SESSIONS_PATH = DATA_DIR / "sessions.json"
RUNLOG_PATH = DATA_DIR / "runs.jsonl"
# Rotated to runs.jsonl.1 once it grows past this.
RUNLOG_MAX_BYTES = int(os.environ.get("ESA_RUNLOG_MAX_BYTES", 5 * 1024 * 1024))

# Real-data guards (UI uploads / scoring). Override via env if needed.
MAX_UPLOAD_BYTES = int(os.environ.get("ESA_MAX_UPLOAD_BYTES", 50 * 1024 * 1024))
MAX_UI_SCORE_ROWS = int(os.environ.get("ESA_MAX_UI_SCORE_ROWS", 20_000))
MAX_TOOL_SCORE_ROWS = int(os.environ.get("ESA_MAX_TOOL_SCORE_ROWS", 50_000))
JOB_TTL_SECONDS = int(os.environ.get("ESA_JOB_TTL_SECONDS", 3600))
JOB_MAX_KEPT = int(os.environ.get("ESA_JOB_MAX_KEPT", 100))

# Live monitor (simulated stream replayed from the Mission1 test file)
ESA_ADB_ROOT = ROOT.parent
STREAM_CSV = Path(os.environ.get(
    "ESA_STREAM_CSV",
    ESA_ADB_ROOT / "data" / "preprocessed" / "multivariate"
    / "ESA-Mission1-semi-supervised" / "84_months.test.csv",
))
MONITOR_DB = Path(os.environ.get("ESA_MONITOR_DB", DATA_DIR / "monitor.sqlite"))
CHANNELS_CSV = ROOT / "knowledge" / "channels.csv"
# "1" starts the monitor with the API; "0" leaves it stopped until asked.
MONITOR_AUTOSTART = os.environ.get("ESA_MONITOR_AUTOSTART", "1") == "1"
# Replay speed as a multiple of real time (2880 = one mission-day per 30 s).
MONITOR_SPEED = float(os.environ.get("ESA_MONITOR_SPEED", 2880))
# Mission time to start from on first run (later runs resume where they stopped).
MONITOR_START = os.environ.get("ESA_MONITOR_START", "")
# Alarms closer than this join one event.
EVENT_GAP_MINUTES = float(os.environ.get("ESA_EVENT_GAP_MINUTES", 10))

# Evaluation view (ground-truth labels; never read by the monitor itself).
# SUPARCO data may have no labels: a missing file just turns the view off.
LABELS_CSV = Path(os.environ.get("ESA_LABELS_CSV", ESA_ADB_ROOT / "data" / "ESA-Mission1" / "labels.csv"))
ANOMALY_TYPES_CSV = Path(os.environ.get("ESA_ANOMALY_TYPES_CSV", ROOT / "knowledge" / "anomaly_types.csv"))
LAB_RESULTS_CSV = ROOT / "knowledge" / "lab_results_84months.csv"
EVAL_ENABLED = os.environ.get("ESA_EVAL_ENABLED", "1") == "1"

# Project root → "import rag", "import scoring"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Agent folder → "import config", "import tools", "import llm"
# (needed when running: cd agent && python agent.py)
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

# MiniLM / transformers should use PyTorch only (avoid TensorFlow import clash).
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")


def load_dotenv() -> None:
    """Load KEY=VALUE pairs from the project .env into os.environ (if missing)."""
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return

    try:
        from dotenv import load_dotenv as _load
    except ImportError:
        # Fallback if python-dotenv is not installed: parse the file ourselves.
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
        return

    _load(env_path, override=False)


# Load once when this module is imported.
load_dotenv()
