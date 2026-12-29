# Live monitoring

The monitor replays the Mission1 test file as if telemetry were arriving from
the satellite, scores each row with the lab Telemanom-ESA full-run model as it
arrives, groups alarms into events and stores them in SQLite. It starts with
the API and needs no file upload.

```
84_months.test.csv ──► ReplaySource ──► OnlineTelemanom ──► RunTracker ──► EventBuilder ──► EventStore
 (later: SUPARCO feed)   seek by date     forecast + NDT      per channel     any channel       data/monitor.sqlite
```

| Module | Job |
|--------|-----|
| `monitor/source.py` | Reads the 7.3 GB CSV in chunks; a one-off byte index (cached in `data/`) makes jump-to-date a seek |
| `monitor/detector.py` | One-step forecast per new row, error smoothing identical to pandas, feeds the threshold |
| `monitor/threshold.py` | Telemanom's dynamic threshold, window by window as errors arrive |
| `monitor/events.py` | Per-channel alarm runs → events; plain-English summary and severity |
| `monitor/store.py` | `events`, `segments`, `coverage`, `state` tables; counting and time filters in SQL |
| `monitor/service.py` | Background thread: speed, pause, jump, warm-up, resume after restart |
| `monitor/cli.py` | Run without the API (testing, calibration) |

## Same results as the offline lab run

Offline Telemanom slides a 2,100-error window forward 70 errors at a time, and
each window may only flag its newest 70 points (the first window: everything
after point 500). Every point is decided once, from errors that came before
it, so the method is already online. The streaming version runs the same
windows as errors arrive, and the smoothing is computed the same way pandas
does it, bit for bit.

`tests/test_monitor_threshold.py` feeds a real Mission1 slice in uneven chunks
and checks that anomalies and alarm segments equal the offline `Errors` code
exactly. The only places a live stream differs from the offline file run:

- **Start of a stream.** Detection needs history, so every start or jump first
  replays the preceding mission-day silently (warm-up). Alarms are counted only
  from the requested time.
- **End of the offline file.** Offline, the last ~30 windows run past the data
  with shrinking history; a live stream decides those points later, with full
  history.
- **Forecasts.** The compiled model (`tf.function`, batches of 512) differs from
  eager prediction by about 1e-7, which can very rarely move a threshold.

Points are decided at most 70 rows (35 minutes of mission time) after they
arrive.

## Events

- A channel's consecutive anomalous points form a run; as offline, points
  `first..last-1` are alarmed and single points are dropped.
- Runs on any channel within **10 minutes** of each other join one event
  (`ESA_EVENT_GAP_MINUTES`).
- An event is **ongoing** while a run is open, and **closes** once 10 minutes
  pass with no new alarm.
- Each event stores start, end, duration, channels, subsystems, peak Telemanom
  score, severity and a one-line summary. Per-channel segments go to `segments`.

### Severity

| Severity | Rule |
|----------|------|
| high | 10 or more channels |
| medium | 3–9 channels, or any event lasting 3 hours or more |
| low | 1–2 channels for under 3 hours |

Calibrated on a two-week replay (2010-05-14 to 2010-05-28, ~6 minutes on the
laptop) compared with ESA's labels, which the monitor itself never reads:

- The anomaly `id_145` (53 channels, from 2010-05-19 00:45) opened as an event
  on **43 channels** at 00:25, and the rare event `id_44` (from 18:03 on
  2010-05-22) as one on **27 channels** at 17:40. Both start 20–23 minutes
  early; the paper notes Telemanom tends to fire early. During the 13-day
  anomaly, further broad events reached 27–46 channels.
- On the nominal days before it the model raised **23 events in 5 days**,
  mostly on 1 channel and none on more than 6. With this rule 19 are "low",
  4 "medium", none "high".
- Telemanom's peak score did **not** separate real from false events (median
  9.4 inside labelled periods, 7.8 outside), so it is stored but not used.

This matches the ESA-ADB paper, which reports low event-wise precision for
Telemanom on the full Mission1 channel set: expect several short low-severity
events per day. Thresholds are in `monitor/events.py`.

## Speed

| Setting | Meaning |
|---------|---------|
| `1` | Real time: one row every 30 s |
| `2880` (default) | One mission-day per 30 s |
| `null` / "max" | As fast as the laptop can score |

Measured on the 16 GB, CPU-only development laptop: **about 4,000× real time**
(one mission-day in ~22 s) including thresholding. Inference uses a compiled
graph and batches of 512, which is ~9× faster than the eager per-batch calls in
`scoring/engine.py`.

## Running it

The API starts the monitor automatically:

```bash
conda activate esa-agent
cd ~/ESA_ADB/esa-telemanom-agent
uvicorn api.main:app --host 127.0.0.1 --port 8100
```

The first start indexes the telemetry file (~2.5 minutes, once). Then:

```bash
curl http://127.0.0.1:8100/monitor/status
curl -X POST http://127.0.0.1:8100/monitor/control -H "Content-Type: application/json" \
     -d '{"action": "jump", "mission_time": "2010-05-17"}'
curl -X POST http://127.0.0.1:8100/monitor/control -H "Content-Type: application/json" \
     -d '{"action": "speed", "speed": 600}'
curl "http://127.0.0.1:8100/monitor/events?start=2010-05-17&end=2010-05-18"
```

Without the API:

```bash
python -m monitor.cli --start "2010-05-14" --days 3 --speed max --db data/monitor_try.sqlite --fresh
```

| Variable | Default | Effect |
|----------|---------|--------|
| `ESA_MONITOR_AUTOSTART` | `1` | `0` keeps the monitor stopped until `start` / `jump` |
| `ESA_MONITOR_SPEED` | `2880` | Starting speed (multiple of real time) |
| `ESA_MONITOR_START` | file start | Mission time for the very first run; later runs resume |
| `ESA_STREAM_CSV` | Mission1 `84_months.test.csv` | Telemetry to replay |
| `ESA_EVENT_GAP_MINUTES` | `10` | Merge gap between alarms |
| `ESA_KB_UPLOADS` | `1` | `0` turns Knowledge Base upload and removal off |
| `ESA_KB_MAX_UPLOAD_BYTES` | 15 MB | Largest document accepted |
| `ESA_MONITOR_DB` | `data/monitor.sqlite` | Event / telemetry database |

## Dashboard (Phase 2)

| Route | Feeds |
|-------|-------|
| `GET /monitor/stream` | Server-sent events, one per second: status, subsystem tiles and the events that changed. The first message (and any after a jump) says `reset: true`, so the page reloads the list |
| `GET /monitor/telemetry?channels=…&hours=24` | Plot data: 5-minute mean / min / max per channel, in standard deviations from the training average, plus events to shade |
| `GET /monitor/health` | Subsystem tiles: red = medium/high event ongoing; amber = low event ongoing, or a medium/high one ended in the last 6 h; green otherwise |
| `GET /monitor/channels` | Target channels grouped by subsystem |

Telemetry for the plot is stored as it streams: target channels downsampled to
5-minute buckets (mean, min, max) in the `telemetry` table, about 200 KB per
mission-day.

The page (`frontend/src/monitor/`) has the status bar and replay controls, the
subsystem tiles, the plot (hand-drawn SVG, no chart library) and the live
anomaly list. The overall status reads **All systems nominal**, **Minor
deviation** (a low-severity event is ongoing) or **Anomaly in progress**
(medium or high). The plot follows the latest event's channels until the user
picks a subsystem or channel.

## Assistant (Phase 3)

The chat answers from the event database through four tools
(`agent/monitor_tools.py`, contracts in `docs/TOOL_CONTRACTS.md`):
`query_anomalies`, `explain_event`, `system_status`, `daily_summary`. The
router sends questions about detected events, days, times and status to the
**monitor** specialist; how-it-works questions go to **knowledge** (RAG).

- "Today" is the **mission day**: each prompt carries the mission clock, and
  the tools resolve "today", "yesterday", "last 6 hours" against it.
- Events are counted by **start time**, so per-day counts add up; an event
  running across midnight is reported as "already in progress".
- Unwatched time is reported as such, never as "no anomalies".
- During warm-up after a start or jump, the clock shows the requested time,
  not the silently replayed day before it.

## Automation, alerts and knowledge base (Phase 4)

**Daily digest.** After each mission midnight the monitor writes a short report of the day
that ended (`digests` table, `GET /monitor/digests`, "Daily digests" tab beside the anomaly
list). It waits 45 mission-minutes (detection decides points up to 35 minutes late) and until
the last anomaly that started that day has closed, so its counts and durations are final, and it uses the same numbers as the assistant's `daily_summary`
(`monitor/digest.py: day_stats`). Partly watched days say so ("Monitored 52% of the day"); a
backward jump deletes digests from the new position on.

**In-app alerts.** A notification appears when an event opens, or grows into a higher
severity, and when a digest is written. The 🔔 control in the header chooses Medium & high
(default), All events or Off, and turns the sound on or off (a short chime; three tones for
high). Settings are per browser. External alerts (email, SMS) are not built.

**Event summaries** are written by a template when an event opens and as it grows
(`monitor/events.py: summarize`), not by the LLM, so they are instant and always match the
stored numbers.

**Knowledge Base page.** Lists the documents the assistant can quote and accepts new ones
(PDF, TXT, Markdown, up to 15 MB). Uploads go to `data/kb_uploads/`, are checked by reading
them, and the RAG index rebuilds in the background (seconds); the API also rebuilds at start
if documents changed. Built-in documents live in `knowledge/docs/`: a Telemanom explainer, an
operator guide and the ESA-ADB paper (PDF; indexed once `pip install pypdf` is done).
Answers end with `Source:` naming the document. Channel lists and the anomaly-type catalogue
moved out of RAG into exact lookup tools. `ESA_KB_UPLOADS=0` turns upload off (deployment:
only administrators add documents).

## Behaviour to know

- **Resume:** the mission clock is saved continuously; after a restart the
  monitor warms up and continues from there. An event that was ongoing at the
  stop is closed.
- **Jumping backwards** deletes events after the new position; they are
  detected again as the replay passes them.
- **Coverage:** `GET /monitor/coverage` lists the mission periods actually
  watched, so "no anomalies" can be told apart from "not monitored" (a jump
  forward leaves a gap).
- **Labels** are never read by the monitor. Comparing events to ESA labels
  belongs to the Evaluation view (Phase 5, below).

## Evaluation view (Phase 5)

The **Evaluation** tab is the only screen that shows ground-truth labels. The
live monitor, alerts, digests and assistant never read them, so the system runs
the same on telemetry without labels (SUPARCO). Code: `evaluation/live.py`,
`api/evaluation_routes.py`, `frontend/src/evaluation/`.

`GET /evaluation?scope=all|anomaly` scores the monitor's events in
`data/monitor.sqlite` against `labels.csv` over the **watched** mission time
(the `coverage` table). It is recomputed on each request (≈0.2 s for 750
events), and the page refreshes every 10 s while open.

Rules are ESA-ADB event-wise, as in TimeEval's `ESAScores`:

| Term | Meaning |
|------|---------|
| Labelled anomaly | One `ID` in labels.csv, on target channels, in scope (`all` = Rare Event + Anomaly, as in the lab run; `anomaly` = Anomaly only) |
| Detected (TP) | Any alarm segment overlaps one of its intervals in time. The channel need not match (ESA rule); `channel_match` says if it did |
| Missed (FN) | Watched, finished, no overlapping alarm |
| Not decided yet | Still running, or ended < 45 mission-minutes before the newest watched time (detection can be 35 min late) |
| False alarm (FP) | A monitor event with no segment overlapping any in-scope labelled interval |
| Repeat alarms | Extra events on an already-hit labelled interval; alarming precision = TP / (TP + repeats) |
| First alarm | Start of the first matching event minus the labelled start (negative = before) |

Differences from the offline lab number (88/91 detected, from
`knowledge/lab_results_84months.csv`, shown beside the live numbers):

- Only labelled anomalies overlapping watched time count; ones the replay only
  partly saw are marked *partly watched*.
- Alarm precision here is matched events / all events. The lab EW precision is
  TNR-corrected and not comparable.
- Monitor events join alarms within 10 minutes on any channel, so an event can
  be a little wider than TimeEval's merged alarm intervals.

Settings: `ESA_LABELS_CSV` (default `../data/ESA-Mission1/labels.csv`),
`ESA_ANOMALY_TYPES_CSV` (default `knowledge/anomaly_types.csv`),
`ESA_EVAL_ENABLED=0` turns the view off. With no labels file the page says the
telemetry has no labels; nothing else changes.
