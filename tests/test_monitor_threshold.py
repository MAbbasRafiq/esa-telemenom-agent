"""Streaming detector must reproduce offline Telemanom on the same predictions.

Uses the demo Mission1 slice (3000 rows). The model's forecasts are recorded
during the streaming run and handed to the offline ``Errors`` code, so the
test isolates smoothing, thresholding and alarm grouping.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from config import MODEL_DIR

from monitor.detector import IncrementalEWM, OnlineTelemanom
from monitor.events import EventBuilder, RunTracker
from scoring.errors import Errors
from scoring.windows import PredictionWindows


def test_incremental_ewm_matches_pandas():
    rng = np.random.default_rng(1)
    e = np.abs(rng.normal(size=(700, 4)))
    e[100:160, 2] = 0.5        # constant stretch (pandas skips the update)
    ewm = IncrementalEWM(105, 4)
    parts = [ewm.update(e[a:b]) for a, b in [(0, 1), (1, 77), (77, 400), (400, 700)]]
    expected = pd.DataFrame(e).ewm(span=105).mean().values
    assert np.array_equal(np.concatenate(parts), expected)


@pytest.fixture(scope="module")
def streamed(demo_sample_csv, model_pack_ok):
    if not model_pack_ok:
        pytest.skip("model pack missing")
    det = OnlineTelemanom(MODEL_DIR)
    frame = pd.read_csv(demo_sample_csv, index_col="timestamp", parse_dates=True)
    values = frame.loc[:, det.input_channels].to_numpy(np.float32)

    predict = det.load_model()
    recorded = []

    def recording(x):
        out = predict(x)
        recorded.append(out[:, 0, :].copy())
        return out

    det._predict = recording
    windows = []
    cuts = [0, 1, 249, 600, 677, 1700, 2333, len(values)]   # uneven chunks
    for a, b in zip(cuts, cuts[1:]):
        windows.extend(det.push(values[a:b]).windows)
    return SimpleNamespace(det=det, frame=frame, values=values,
                           windows=windows, yhat32=np.concatenate(recorded))


def _offline(streamed):
    det = streamed.det
    c = det.contract
    gen = PredictionWindows(
        np.expand_dims(streamed.values, 0), det.means, det.stds,
        c["input_channel_indices"], c["target_channel_indices"],
        window_size=c["window_size"], prediction_window_size=c["prediction_window_size"],
        batch_size=c["batch_size"],
    )
    yhat = streamed.yhat32 * det.stds[det.tgt_idx] + det.means[det.tgt_idx]
    cfg = SimpleNamespace(**c)
    channel = SimpleNamespace(generator_test=gen, id=c["target_channels"])
    errors = Errors(channel, SimpleNamespace(y_hat=yhat), cfg, run_id="t", save=False)
    out = []
    for idx in c["target_channel_indices"]:
        errors.process_batches(channel, idx)
        out.append((np.asarray(errors.i_anom, dtype=np.int64), list(errors.E_seq)))
    return out, len(errors.e_s)


def test_streaming_threshold_matches_offline(streamed):
    offline, n_errors = _offline(streamed)
    frontier = max(w.evaluated_to for w in streamed.windows)
    # Offline's last windows run past the data with shrinking history; they
    # only decide the final batch, which a live stream decides later.
    limit = min(frontier, n_errors - streamed.det.contract["batch_size"])
    assert limit > 2000

    n_checked = 0
    for c, (off_idx, _) in enumerate(offline):
        live = np.concatenate([w.anomalies[c] for w in streamed.windows])
        np.testing.assert_array_equal(live[live < limit], off_idx[off_idx < limit])
        n_checked += int((off_idx < limit).sum())
    assert n_checked > 0, "slice should contain anomalies to compare"


def test_alarm_segments_match_offline_alarms(streamed):
    offline, n_errors = _offline(streamed)
    det = streamed.det
    limit = min(max(w.evaluated_to for w in streamed.windows),
                n_errors - det.contract["batch_size"]) - 1
    ts = streamed.frame.index
    tracker = RunTracker(det.target_channels, lambda k: ts[k + det.window])
    closed, still_open = tracker.update(streamed.windows)

    live = np.zeros((n_errors, len(det.target_channels)), dtype=bool)
    for seg in closed + still_open:
        live[seg.start:seg.end, det.target_channels.index(seg.channel)] = True
    off = np.zeros_like(live)
    for c, (_, e_seq) in enumerate(offline):
        for a, b in e_seq:
            off[a:b, c] = True
    np.testing.assert_array_equal(live[:limit], off[:limit])

    builder = EventBuilder(gap=20)
    events = builder.process(closed, still_open, tracker.frontier)
    assert events, "demo slice has known events"
    for ev in events:
        assert ev.start_ts <= ev.end_ts
        assert ev.channels
