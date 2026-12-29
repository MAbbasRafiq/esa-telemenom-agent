"""Streaming Telemanom dynamic thresholding (NDT).

Offline, ``scoring.errors.Errors.process_batches`` slides a window of
``h = smoothing_window_size * batch_size`` smoothed errors (2100) forward in
steps of ``batch_size`` (70). Window 0 may flag anything after the first
``num_to_ignore`` points; every later window may only flag its newest
``batch_size`` points. Each error index is therefore decided exactly once,
using only errors that came before it, so the method is naturally online.

This module replays that logic window by window as errors arrive. It keeps
the offline arithmetic (same thresholds, buffers, pruning and scores) and only
vectorises two pure-Python loops, so results match ``process_batches`` for
every full window. ``tests/test_monitor_threshold.py`` checks this against the
offline code on a real Mission1 slice.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

SD_LIM = 12.0
_EMPTY = np.array([], dtype=np.int64)


@dataclass
class ThresholdConfig:
    """The Telemanom settings the threshold depends on (from contract.json)."""

    window_size: int = 250          # look-back length; sets num_to_ignore
    batch_size: int = 70
    smoothing_window_size: int = 30
    error_buffer: int = 100
    p: float = 0.13
    min_error_value: float = 0.0

    @classmethod
    def from_contract(cls, contract: dict) -> "ThresholdConfig":
        return cls(
            window_size=int(contract["window_size"]),
            batch_size=int(contract["batch_size"]),
            smoothing_window_size=int(contract["smoothing_window_size"]),
            error_buffer=int(contract["error_buffer"]),
            p=float(contract["p"]),
            min_error_value=float(contract["min_error_value"]),
        )

    @property
    def history(self) -> int:
        """Errors per threshold window (h)."""
        return self.smoothing_window_size * self.batch_size

    @property
    def num_to_ignore(self) -> int:
        """Offline value for a long stream (test set >= 2500 rows)."""
        return self.window_size * 2


def _buffered(hits: np.ndarray, buffer: np.ndarray, n: int) -> np.ndarray:
    """hits ± buffer, clipped to [0, n), sorted and unique (offline expansion)."""
    if len(hits) == 0:
        return _EMPTY
    cand = np.concatenate(
        (hits, (hits[:, None] + buffer).ravel(), (hits[:, None] - buffer).ravel())
    )
    cand = cand[(cand < n) & (cand >= 0)]
    return np.unique(cand)


def _groups(idx: np.ndarray) -> List[Tuple[int, int]]:
    """Consecutive runs in sorted unique indices, as (first, last)."""
    if len(idx) == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) != 1)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [len(idx) - 1]))
    return [(int(idx[s]), int(idx[e])) for s, e in zip(starts, ends)]


def _sequences(idx: np.ndarray) -> List[Tuple[int, int]]:
    """Runs longer than one point (offline ``E_seq``)."""
    return [(a, b) for a, b in _groups(idx) if a != b]


def _find_epsilon(e: np.ndarray, mean: float, sd: float, error_buffer: int) -> float:
    """ErrorWindow.find_epsilon: the z that best separates anomalies."""
    epsilon_best = mean + SD_LIM * sd
    if sd == 0.0:
        return epsilon_best
    n = len(e)
    buffer = np.arange(1, error_buffer)
    max_score = -np.inf
    for z in np.arange(2.5, SD_LIM, 0.5):
        epsilon = mean + (sd * z)
        hits = np.argwhere(e >= epsilon).reshape(-1)
        if len(hits) == 0:
            break
        pruned = e[e < epsilon]
        i_anom = _buffered(hits, buffer, n)
        n_seq = len(_sequences(i_anom))
        mean_perc_decrease = (mean - np.mean(pruned)) / mean
        sd_perc_decrease = (sd - np.std(pruned)) / sd
        score = (mean_perc_decrease + sd_perc_decrease) / (n_seq ** 2 + len(i_anom))
        if score >= max_score and n_seq <= 5 and len(i_anom) < (n * 0.5):
            max_score = score
            epsilon_best = mean + z * sd
    return epsilon_best


def _compare(
    e: np.ndarray,
    e_max: float,
    epsilon: float,
    sd: float,
    sd_values: float,
    inter_range: float,
    window_num: int,
    history: np.ndarray,
    cfg: ThresholdConfig,
):
    """ErrorWindow.compare_to_epsilon → (i_anom, E_seq, non_anom_max)."""
    n = len(e)
    if (
        not (sd > (0.05 * sd_values) or e_max > (0.05 * inter_range))
        or n < cfg.error_buffer
        or not e_max > cfg.min_error_value
    ):
        return _EMPTY, [], -np.inf

    hits = np.argwhere((e >= epsilon) & (e > 0.05 * inter_range)).reshape(-1)
    if len(hits) == 0:
        return _EMPTY, [], -np.inf
    i_anom = _buffered(hits, np.arange(1, cfg.error_buffer + 1), n)

    if window_num == 0:
        i_anom = i_anom[i_anom >= cfg.num_to_ignore]
    else:
        i_anom = i_anom[i_anom >= n - cfg.batch_size]
    if len(i_anom) == 0:
        return _EMPTY, [], -np.inf

    batch_position = window_num * cfg.batch_size
    window_indices = np.arange(0, n) + batch_position
    window_indices = np.setdiff1d(
        window_indices, np.append(history, i_anom + batch_position)
    )
    candidates = np.unique(window_indices - batch_position)
    non_anom_max = -np.inf if len(candidates) == 0 else np.max(np.take(e, candidates))
    return i_anom, _sequences(i_anom), non_anom_max


def _prune(i_anom, E_seq, e, non_anom_max, p):
    """ErrorWindow.prune_anoms: drop sequences too close to the next error level."""
    if len(E_seq) == 0:
        return i_anom
    E_seq_max = np.array([np.max(e[a:b + 1]) for a, b in E_seq])
    ranked = np.append(np.sort(E_seq_max)[::-1], [non_anom_max])
    i_to_remove = np.array([], dtype=bool)
    for i in range(0, len(ranked) - 1):
        if (ranked[i] - ranked[i + 1]) / ranked[i] < p:
            i_to_remove = np.append(i_to_remove, np.argwhere(E_seq_max == ranked[i]))
        else:
            i_to_remove = np.array([], dtype=bool)
    i_to_remove[::-1].sort()
    if len(i_to_remove) > 0:
        E_seq = np.delete(E_seq, i_to_remove, axis=0)
    if len(E_seq) == 0:
        return _EMPTY
    keep = np.concatenate([np.arange(s[0], s[-1] + 1) for s in E_seq])
    return i_anom[np.isin(i_anom, keep)]


def evaluate_window(
    e_s: np.ndarray,
    y: np.ndarray,
    window_num: int,
    history: np.ndarray,
    cfg: ThresholdConfig,
):
    """One offline ErrorWindow for one channel.

    e_s: smoothed errors of the window; y: the channel values offline pairs with
    it; history: earlier anomalies (global error indices).
    Returns (anomalous indices within the window, [(first, last, score)] local).
    """
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.mean(e_s)
        sd = np.std(e_s)
        e_inv = mean + (mean - e_s)
        sd_values = np.std(y)
        perc_high, perc_low = np.percentile(y, [95, 5])
        inter_range = perc_high - perc_low
        e_max = np.max(e_s)

        eps = _find_epsilon(e_s, mean, sd, cfg.error_buffer)
        eps_inv = _find_epsilon(e_inv, mean, sd, cfg.error_buffer)

        ia, seq, nam = _compare(e_s, e_max, eps, sd, sd_values, inter_range, window_num, history, cfg)
        iv, seq_v, nam_v = _compare(e_inv, e_max, eps_inv, sd, sd_values, inter_range, window_num, history, cfg)
        if len(ia) == 0 and len(iv) == 0:
            return _EMPTY, []

        ia = _prune(ia, seq, e_s, nam, cfg.p)
        iv = _prune(iv, seq_v, e_inv, nam_v, cfg.p)
        if len(ia) == 0 and len(iv) == 0:
            return _EMPTY, []

        i_anom = np.sort(np.unique(np.append(ia, iv))).astype(int)
        denom = mean + sd
        scores = []
        for a, b in _groups(i_anom):
            seg = slice(a, b + 1)
            score = np.max(np.abs(e_s[seg] - eps) / denom)
            inv_score = np.max(np.abs(e_inv[seg] - eps_inv) / denom)
            scores.append((a, b, float(max(score, inv_score))))
    return i_anom, scores


@dataclass
class WindowResult:
    """What one threshold step decided, in global error indices."""

    evaluated_from: int                       # first error index decided here
    evaluated_to: int                         # exclusive
    anomalies: List[np.ndarray]               # per channel, sorted indices
    scores: List[List[Tuple[int, int, float]]] = field(default_factory=list)


class StreamingThreshold:
    """Runs offline NDT windows as smoothed errors arrive (all target channels).

    Feed it ``push_rows`` with each new telemetry row's target-channel values
    (every row, including the first ``window_size``) and ``push_errors`` with
    each new smoothed error row. Error index k belongs to row k + window_size.
    """

    def __init__(self, cfg: ThresholdConfig, n_channels: int):
        self.cfg = cfg
        self.n_channels = n_channels
        self.h = cfg.history
        self._e = np.empty((0, n_channels), dtype=np.float64)
        self._e_start = 0            # global error index of self._e[0]
        self._y = np.empty((0, n_channels), dtype=np.float64)
        self._y_start = 0            # global row index of self._y[0]
        self._n_errors = 0
        self._next_window = 0
        self._filled = False
        self._history = [np.array([], dtype=np.float64) for _ in range(n_channels)]

    @property
    def evaluated_to(self) -> int:
        """Error indices below this have been decided."""
        if self._next_window == 0:
            return 0
        return self.h + self.cfg.batch_size * (self._next_window - 1)

    def push_rows(self, values: np.ndarray) -> None:
        self._y = np.concatenate((self._y, np.asarray(values, dtype=np.float64)))

    def push_errors(self, e_s: np.ndarray) -> List[WindowResult]:
        self._e = np.concatenate((self._e, np.asarray(e_s, dtype=np.float64)))
        self._n_errors += len(e_s)
        results = []
        while True:
            i = self._next_window
            prior = i * self.cfg.batch_size
            end = prior + self.h
            if self._n_errors < end:
                break
            if i == 0 and not self._filled:
                self._fill_start()
            results.append(self._run_window(i, prior, end))
            self._next_window += 1
            self._trim()
        return results

    def _fill_start(self) -> None:
        """Offline replaces the first window_size smoothed errors by their mean."""
        n_fill = min(self.cfg.window_size, self._n_errors)
        stop = min(self.cfg.window_size * 2, self._n_errors)
        mean_start = np.mean(self._e[:stop], axis=0)
        self._e[:n_fill] = mean_start
        self._filled = True

    def _run_window(self, i: int, prior: int, end: int) -> WindowResult:
        e_win = self._e[prior - self._e_start:end - self._e_start]
        # Offline pairs error window [prior, end) with telemetry rows
        # [prior, end) (not rows + window_size); kept as-is for fidelity.
        y_win = self._y[prior - self._y_start:end - self._y_start]
        anomalies, scores = [], []
        for c in range(self.n_channels):
            hist = self._history[c]
            local, sc = evaluate_window(e_win[:, c], y_win[:, c], i, hist, self.cfg)
            glob = local + prior
            if len(glob):
                self._history[c] = np.append(hist, glob)
            anomalies.append(glob.astype(np.int64))
            scores.append([(a + prior, b + prior, s) for a, b, s in sc])
        lo = self.cfg.num_to_ignore if i == 0 else end - self.cfg.batch_size
        return WindowResult(lo, end, anomalies, scores)

    def _trim(self) -> None:
        """Drop errors, rows and history no future window can touch."""
        keep_from = self._next_window * self.cfg.batch_size
        if keep_from - self._e_start > 4 * self.cfg.batch_size:
            self._e = self._e[keep_from - self._e_start:]
            self._e_start = keep_from
        if keep_from - self._y_start > 4 * self.cfg.batch_size:
            self._y = self._y[keep_from - self._y_start:]
            self._y_start = keep_from
        for c in range(self.n_channels):
            h = self._history[c]
            if len(h) and h[0] < keep_from:
                self._history[c] = h[h >= keep_from]
