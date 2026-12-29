# ESA Telemanom Agent

**Live anomaly monitor** (Telemanom on a replayed telemetry stream) plus a LangGraph
**multi-agent assistant**: Router → Knowledge (RAG) / Monitor (event database) →
Verifier. CLI + **FastAPI** + **React** UI.  
One conda env: `esa-agent` (Python). Frontend needs Node.js (also installable into
`esa-agent` via conda-forge).

## Layout

```text
esa-telemenom-agent/
  knowledge/     ← RAG corpus
  model/         ← lab weights + contract
  rag/           ← FAISS build + retrieve
  scoring/       ← Telemanom infer + ESAScores
  monitor/       ← live monitor: replay, online Telemanom, events, digests, SQLite
  evaluation/    ← Evaluation view: monitor events vs ESA labels (only place labels are read)
  knowledge/docs ← built-in knowledge-base documents (explainer, operator guide, paper)
  agent/         ← CLI + LangGraph multi-agent
    config.py    ← paths + .env
    tools.py     ← retrieve_knowledge (+ offline score/compare lab tools)
    lookup_tools.py  ← lookup_channels / lookup_anomaly_types (exact tables)
    monitor_tools.py ← query_anomalies / explain_event / system_status / daily_summary
    lc_tools.py  ← LangChain wrappers + observation trim
    session.py   ← chat titles
    multi_agent.py ← Router → Knowledge | Monitor → Verifier (mission clock in prompts)
    verify.py    ← numeric grounding check (no LLM)
    runlog.py    ← one JSON line per turn (data/runs.jsonl)
    graph.py     ← compiled graph + SQLite checkpointer
    llm.py       ← provider config + run_agent() entry
    agent.py     ← terminal entrypoint
  api/           ← FastAPI HTTP wrapper (thread_id sessions)
  frontend/      ← React + Vite + Tailwind
  samples/       ← small CSV windows for demos / tests
  docs/          ← TOOL_CONTRACTS.md (stable tool I/O)
  tests/         ← pytest regression (RAG + score/compare + routing)
  data/          ← checkpoints, sessions.json, runs.jsonl (gitignored)
```

## Setup

```bash
conda activate esa-agent
git clone https://github.com/MAbbasRafiq/esa-telemenom-agent.git
cd esa-telemenom-agent
pip install -r requirements.txt
cp .env.example .env   # set GROQ_API_KEY=...
```

Prefer Python 3.9–3.11 so TensorFlow can load lab `model.h5`.

Build the FAISS index once (the API also rebuilds it by itself when documents change):

```bash
python -m rag.build_index
```

## RAG only (no LLM)

```bash
python -m rag.query "What is the look-back window size?"
```

## Agent (CLI)

```bash
cd agent

# Facts from knowledge/
python agent.py "What is the window size?"

# What the live monitor detected (reads data/monitor.sqlite)
python agent.py "How many anomalies were detected yesterday, and when?"
```

## FastAPI (HTTP)

From the **project root** (not `agent/`):

```bash
conda activate esa-agent
cd esa-telemenom-agent
uvicorn api.main:app --reload --host 127.0.0.1 --port 8100
```

Ports for **this** project (so it can sit beside another app on 8000 / 5173):

| Service | Port |
|---------|------|
| FastAPI | **8100** |
| React (Vite) | **5180** |

- Docs: http://127.0.0.1:8100/docs  
- Health: http://127.0.0.1:8100/health  

Example:

```bash
curl -X POST http://127.0.0.1:8100/agent/run \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the look-back window size?", "k": 3}'
```

CORS allows the React origin on port 5180.

## React UI

Needs **two terminals**: API + Vite.

```bash
# Terminal 1 — FastAPI
conda activate esa-agent
cd esa-telemenom-agent
uvicorn api.main:app --reload --host 127.0.0.1 --port 8100

# Terminal 2 — React (Node required)
conda activate esa-agent   # if node was installed into this env
cd esa-telemenom-agent/frontend
npm install
npm run dev
```

Open http://127.0.0.1:5180. Four screens, with the monitor status bar always on top:

- **Live monitor** (default): overall status (nominal / minor deviation / anomaly),
  mission clock, replay controls (pause, speed, jump to date), one tile per
  subsystem, a live telemetry plot with detected anomalies shaded, and the
  anomaly list on the right, pushed live from `GET /monitor/stream`. Click an
  event (in the list or the plot) to see it with 3 hours either side.
- **Knowledge base**: the documents the assistant can quote, with upload (PDF / TXT /
  Markdown) and removal of uploaded ones.
- **Evaluation** (analysts): the monitor's detections vs ESA ground-truth labels over the
  watched mission time: detected / missed / false alarms, event-wise confusion matrix,
  comparison with the offline lab run, and a timeline. The only screen that uses labels
  (`GET /evaluation`; see docs/LIVE_MONITORING.md).
- Alerts: a notification and chime when a medium/high event opens (🔔 in the header), and
  a daily digest after each mission midnight ("Daily digests" tab on the monitor).
- **Assistant**: the chat. Telemetry is never uploaded; the assistant answers
  from the live monitor's events ("how many anomalies today, and when?",
  "summary of yesterday", "tell me about event #183") in mission time.
  Suggested questions on the empty screen; type `/` for more. The left rail lists past **Chats** (`GET /sessions`); clicking
  one replays it and keeps writing to that `thread_id`, `×` forgets it.

Optional: `frontend/.env` with `VITE_API_BASE` if the API is not on port 8100.

## Live monitor

The API also runs a **live monitor**: it replays the Mission1 test file as a
continuous stream, scores each row with the lab model as it arrives, groups
alarms into events and stores them in `data/monitor.sqlite`. No upload needed.

- `GET /monitor/status` — phase, mission clock, speed, ongoing event
- `POST /monitor/control` — `start` / `pause` / `resume` / `speed` / `jump`
- `GET /monitor/events?start=…&end=…` — events and exact totals (also by channel, subsystem, severity)
- `GET /monitor/coverage` — which mission periods were actually watched
- `GET /monitor/stream` — server-sent events: status, subsystem tiles, changed events (the dashboard)
- `GET /monitor/telemetry`, `/monitor/health`, `/monitor/channels` — plot data, tiles, channel list

Streaming detection gives the same anomalies as the offline lab code
(`tests/test_monitor_threshold.py`). Design, speed and settings:
[`docs/LIVE_MONITORING.md`](docs/LIVE_MONITORING.md). Set
`ESA_MONITOR_AUTOSTART=0` to keep it off.

## Tools

| Tool | Uses | Owned by |
|------|------|----------|
| `retrieve_knowledge` | FAISS over the knowledge-base documents (cites its source) | `knowledge` agent |
| `lookup_channels` | `channels.csv`, exact | `knowledge` agent |
| `lookup_anomaly_types` | `anomaly_types.csv`, exact | `knowledge` agent |
| `query_anomalies` | event DB: counts / lists by day, time range, last N hours, channel, subsystem, severity | `monitor` agent |
| `explain_event` | event DB: one event with per-channel periods | `monitor` agent |
| `system_status` | monitor state, ongoing event, last 24 h | `monitor` agent |
| `daily_summary` | event DB: one mission day | `monitor` agent |

Counts come from SQL over the event database, never from RAG. Each monitor
tool states the mission time it used, the period it understood ("today" =
the mission day, not the wall clock) and how much of it was monitored.
Contracts: `docs/TOOL_CONTRACTS.md`.

**Runtime:** LangGraph multi-agent (`agent/graph.py`) with **SQLite** checkpointing
under `data/langgraph_checkpoints.sqlite`, plus chat titles in
`data/sessions.json`. Pass / reuse `thread_id` so follow-ups keep memory across
API restarts (same machine).

**Sessions:** `GET /sessions` lists past chats newest first,
`GET /sessions/{id}` replays one as question/answer turns (read straight from the
checkpointer, so it works without an API key), `DELETE /sessions/{id}` drops the
session and its history. A chat is titled by its first question.

**Async jobs (UI):** `POST /agent/jobs` with JSON `{question, thread_id}` queues a
run; poll `GET /agent/jobs/{id}` for progress steps. `POST /agent/run` is the
sync version for curl. Finished jobs are purged after ~1 h / max 100 kept.

**Multi-agent:** `Router` picks one specialist per turn — `knowledge` (RAG) or
`monitor` (event database). Questions with a day, a time, "today" or an event
number go to `monitor`. A keyword fallback (`heuristic_route`) covers router
failures; it is tested in `tests/test_routing.py` (no LLM needed). Every
specialist prompt carries the current mission time.

**Answer check:** a `verifier` node runs after every specialist
(`agent/verify.py`, pure Python — no extra LLM call), in two passes:

1. **Label check** — `EW_precision = 0.40` in the answer must equal what the tool
   printed for that name, so recall reported as precision is caught
   (`0.40 (tool says 0.68125)`).
2. **Value check** — any remaining number must appear in this turn's tool
   output as a whole number ("7 anomalies" is not backed by "19:47").

Flags come back as `unverified_claims` and the UI marks them under the answer.
Rounding (`0.681250` → `0.68`), percentages (`68%`) and metric names
(`AFF_F_0.50`) are accepted; a stale observation from an earlier turn is not.

**Run log:** every turn appends one JSON line to `data/runs.jsonl` — route, tools,
`duration_ms`, unverified count, and any error. Rotated at 5 MB
(`ESA_RUNLOG_MAX_BYTES`); read it with `runlog.read_turns()`.

## Tests (regression)

Score/compare tests need FAISS index + `model/model.h5` +
`samples/demo_known_events.csv`. Routing, verifier, run-log and session tests are
pure Python. Nothing here calls the LLM.

| File | Covers |
|------|--------|
| `test_retrieve.py` | FAISS retrieval |
| `test_tool_contracts.py` | tool I/O shapes |
| `test_score_compare.py` | scoring + alarms reuse |
| `test_routing.py` | router keywords, tool sets, mission clock in prompts |
| `test_monitor_tools.py` | assistant tools: periods, filters, coverage, verifier |
| `test_phase4.py` | daily digests, document chunking, upload → reindex → retrieve, lookups |
| `test_verify.py` | label mismatches + unsupported numbers |
| `test_esa_metrics_guard.py` | empty-slice message |
| `test_runlog.py` | `data/runs.jsonl` lines + rotation |
| `test_sessions.py` | chat titles, ordering, history replay |

```bash
conda activate esa-agent
cd esa-telemenom-agent
pip install -r requirements.txt
python -m rag.build_index   # if index missing
pytest tests/ -q
```

Score/compare tests use a short `max_rows=500` slice so CPU runs stay reasonable.
