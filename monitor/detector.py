"""Online Telemanom-ESA: score telemetry rows as they arrive.

Each new row r (once 250 rows of history exist) gets a one-step forecast from
the lab model, the forecast error is exponentially smoothed exactly as pandas
does offline, and the smoothed errors go to the streaming threshold.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from .threshold import StreamingThreshold, ThresholdConfig, WindowResult

PREDICT_BATCH = 512


@dataclass
class DetectorUpdate:
    """Result of pushing one chunk of rows."""

    windows: List[WindowResult]
    rows_seen: int              # total rows pushed so far


class IncrementalEWM:
    """pandas ``ewm(span=..., adjust=True).mean()`` one row at a time (bit-exact)."""

    def __init__(self, span: float, n_channels: int):
        self.factor = 1.0 - 2.0 / (span + 1.0)
        self.weighted: Optional[np.ndarray] = None
        self.old_wt = np.ones(n_channels)

    def update(self, e: np.ndarray) -> np.ndarray:
        out = np.empty_like(e, dtype=np.float64)
        start = 0
        if self.weighted is None:
            self.weighted = e[0].astype(np.float64).copy()
            out[0] = self.weighted
            start = 1
        w, ow = self.weighted, self.old_wt
        for i in range(start, len(e)):
            cur = e[i]
            ow = ow * self.factor
            w = np.where(w != cur, (ow * w + cur) / (ow + 1.0), w)
            ow = ow + 1.0
            out[i] = w
        self.weighted, self.old_wt = w, ow
        return out


class OnlineTelemanom:
    """Holds the model, the rolling buffers and the streaming threshold."""

    def __init__(self, artifacts_dir: Path, model=None):
        self.artifacts_dir = Path(artifacts_dir)
        self.contract = json.loads((self.artifacts_dir / "contract.json").read_text())
        self.input_channels: List[str] = list(self.contract["input_channels"])
        self.target_channels: List[str] = list(self.contract["target_channels"])
        self.tgt_idx = list(self.contract["target_channel_indices"])
        self.window = int(self.contract["window_size"])
        self.means = np.atleast_1d(np.loadtxt(self.artifacts_dir / "model.h5.means"))
        self.stds = np.atleast_1d(np.loadtxt(self.artifacts_dir / "model.h5.stds"))
        cfg = ThresholdConfig.from_contract(self.contract)
        span = cfg.batch_size * cfg.smoothing_window_size * float(self.contract["smoothing_perc"])
        self._span = int(span)
        self._cfg = cfg
        self._predict = model  # callable(np.ndarray[b, window, n_in]) -> np.ndarray[b, pw, n_out]
        self.reset()

    def reset(self) -> None:
        """Forget all history (new stream / jump)."""
        n_in = len(self.input_channels)
        self._raw = np.empty((0, n_in), dtype=np.float32)    # last `window` raw rows
        self._norm = np.empty((0, n_in), dtype=np.float32)
        self.rows_seen = 0
        self.ewm = IncrementalEWM(self._span, len(self.target_channels))
        self.threshold = StreamingThreshold(self._cfg, len(self.target_channels))

    # -- model -------------------------------------------------------------

    def load_model(self):
        if self._predict is not None:
            return self._predict
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
        from tensorflow.keras.models import load_model

        keras_model = load_model(self.artifacts_dir / "model.h5", compile=False)
        spec = tf.TensorSpec([None, self.window, len(self.input_channels)], tf.float32)

        @tf.function(input_signature=[spec])
        def _fn(x):
            return keras_model(x, training=False)

        self._predict = lambda x: _fn(x).numpy()
        return self._predict

    # -- streaming ---------------------------------------------------------

    def push(self, values: np.ndarray) -> DetectorUpdate:
        """Push raw rows (n, 87) in contract input order; returns decided windows."""
        values = np.asarray(values, dtype=np.float32)
        if len(values) == 0:
            return DetectorUpdate([], self.rows_seen)
        norm = ((values - self.means) / self.stds).astype(np.float32)
        raw = np.concatenate((self._raw, values))
        nrm = np.concatenate((self._norm, norm))
        first_new = len(self._raw)        # position of the first new row in raw

        self.threshold.push_rows(values[:, self.tgt_idx])

        # Rows that can be forecast: position p >= window.
        start = max(first_new, self.window)
        windows: List[WindowResult] = []
        if start < len(raw):
            yhat = self._forecast(nrm, start, len(raw))
            actual = raw[start:, self.tgt_idx]
            e = np.abs(yhat - actual)
            windows = self.threshold.push_errors(self.ewm.update(e))

        self._raw = raw[-self.window:]
        self._norm = nrm[-self.window:]
        self.rows_seen += len(values)
        return DetectorUpdate(windows, self.rows_seen)

    def _forecast(self, nrm: np.ndarray, start: int, stop: int) -> np.ndarray:
        predict = self.load_model()
        view = np.lib.stride_tricks.sliding_window_view(nrm, self.window, axis=0)
        # view[j] = rows j..j+window-1 as (n_in, window); forecast for row j+window
        out = []
        for b in range(start, stop, PREDICT_BATCH):
            e = min(b + PREDICT_BATCH, stop)
            x = np.ascontiguousarray(view[b - self.window:e - self.window].transpose(0, 2, 1))
            out.append(predict(x)[:, 0, :])
        yhat = np.concatenate(out).astype(np.float32)
        return yhat * self.stds[self.tgt_idx] + self.means[self.tgt_idx]


def error_index_to_row(k: int, window: int) -> int:
    return k + window


def frame_values(frame: pd.DataFrame, input_channels: List[str]) -> np.ndarray:
    return frame.loc[:, input_channels].to_numpy(dtype=np.float32)
