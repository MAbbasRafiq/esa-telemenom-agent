# Tool contracts

Stable input/output rules for the assistant's tools. All tools return a
**plain string** (the LLM observation). Numbers in the final answer are
checked against these strings by the verifier (`agent/verify.py`).

| Specialist | Tools |
|------------|-------|
| `knowledge` | `retrieve_knowledge`, `lookup_channels`, `lookup_anomaly_types` |
| `monitor` | `query_anomalies`, `explain_event`, `system_status`, `daily_summary` |

Telemetry is never uploaded: monitor tools read the live monitor's event
database (`data/monitor.sqlite`, via `monitor/access.py`).

---

## `retrieve_knowledge` (`agent/tools.py`)

| | |
|--|--|
| **Purpose** | Search the knowledge-base documents (FAISS, MiniLM embeddings) |
| **Corpus** | `knowledge/model_card.txt`, lab results summary, `knowledge/docs/*` (built-in), `data/kb_uploads/*` (uploaded on the Knowledge Base page) |
| **Inputs** | `query` (str), `k` (int, default 5, clamped to 1–8) |
| **Success** | Ranked blocks: `[1] score=0.731 source="<document title>", section "<heading>"` (or `page N`) then the passage |
| **Empty** | `"No chunks found."` |
| **Answer rule** | The knowledge specialist ends with `Source:` and the document name(s) |

## `lookup_channels` / `lookup_anomaly_types` (`agent/lookup_tools.py`)

Exact table lookups, not RAG (a similarity search cannot list every channel of a subsystem).

| Tool | Inputs | Output |
|------|--------|--------|
| `lookup_channels` | `channel`, `subsystem`, `targets_only` (all optional) | Matching rows of `channels.csv` with a count of monitored targets; no arguments = per-subsystem counts |
| `lookup_anomaly_types` | `anomaly_id`, `anomaly_class`, `category` (all optional) | Rows of `anomaly_types.csv`; no arguments = counts by category, dimensionality, locality, length |

---

## Monitor tools (`agent/monitor_tools.py`)

Every monitor tool output starts with the **mission time** it used
(`Mission time now: 2010-06-22 19:47 (Tuesday)…`). All times are mission time.

### `query_anomalies`

| | |
|--|--|
| **Purpose** | Exact counts and lists of detected events |
| **Period** (one of) | `day` (`today`, `yesterday`, `N days ago`, `YYYY-MM-DD`) · `start` / `end` (`YYYY-MM-DD HH:MM`) · `last_hours` · none = everything monitored |
| **Filters** | `channel` (`17`, `Ch 17`, `channel_17`), `subsystem` (`6`, `subsystem_6`), `min_severity` (`low` / `medium` / `high`) |
| **Counting rule** | Events are counted by **start time** inside the period, so daily counts add up. Events already running when the period began are listed separately. |
| **Coverage** | States how much of the period was monitored; says `NONE of this period` instead of "no anomalies" for unwatched time |
| **Future** | Periods past the mission clock are cut at it; a period that starts in the future is refused |
| **Output** | Count by severity, per-day counts for multi-day periods, Markdown table of up to 25 events |

### `explain_event`

| | |
|--|--|
| **Inputs** | `event_id` (int) |
| **Output** | Times, duration, status, severity with the rule that set it, subsystems, peak score, per-channel alarm periods, previous / next event |
| **Missing** | `Event #N does not exist…` (e.g. removed by a backward jump) |

### `system_status`

| | |
|--|--|
| **Inputs** | none |
| **Output** | Monitor phase and replay speed, overall state (nominal / minor deviation / anomaly in progress), ongoing events, last 24 h counts, monitored period |

### `daily_summary`

| | |
|--|--|
| **Inputs** | `day` (default `today`) |
| **Output** | Counts by severity, previous day for comparison, first / last, longest, widest, total anomalous time, subsystems and channels most involved, event table |
| **Shared numbers** | Uses `monitor.digest.day_stats`, the same function as the on-screen daily digest |

---

## Offline lab tools (not used by the assistant)

`tool_score_telemetry` and `tool_compare_alarms_to_labels` in `agent/tools.py`
still score a CSV slice and compare it with ESA labels. They are kept for the
offline lab path and its tests (and the future Evaluation view); the
assistant no longer exposes them.
