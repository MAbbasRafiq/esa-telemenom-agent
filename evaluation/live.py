"""Score the live monitor's events against the ESA-ADB labels, over watched time only.

Rules follow the ESA-ADB event-wise metric (``ESAScores`` in TimeEval, and
``scripts/telemanom_event_confusion_matrix.py``):

- One labelled anomaly = one ``ID`` in labels.csv (it may span several channels
  and intervals). Only target channels and the chosen categories count.
- **Detected (TP)**: at least one alarm segment overlaps any of its intervals in
  time. As in ESA-ADB the channel does not have to match; ``channel_match`` says
  whether it also did.
- **Missed (FN)**: watched, finished, and no alarm overlapped it.
- **False alarm (FP)**: a monitor event none of whose segments overlaps any
  in-scope labelled interval.
- **Redundant**: extra events on a labelled interval already hit
  (alarming precision = TP / (TP + redundant)).

What is different from the offline lab number, and why:

- Only labelled anomalies that overlap **watched** mission time are scored
  (the replay may have jumped). ``partly_watched`` marks ones the monitor saw
  only part of.
- A labelled anomaly that is still running, or ended within the detection
  delay of the newest watched time, is **pending**, not missed: the monitor can
  still flag it.
- Precision here is plain matched-events / all-events. ESA's EW precision is
  TNR-corrected, so the two are not the same number.
"""
from __future__ import annotations

import fractions
import threading
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Detection decides a point at most 35 mission-minutes after it arrives
# (docs/LIVE_MONITORING.md); a labelled anomaly is only "missed" once this
# much watched time has passed after it ended.
SETTLE = pd.Timedelta(minutes=45)

SCOPES: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "all": ("Rare events and anomalies", ("Rare Event", "Anomaly")),
    "anomaly": ("Anomalies only", ("Anomaly",)),
}
# Column prefix of each scope in the lab results.csv
_LAB_PREFIX = {"all": "Rare Event_Anomaly", "anomaly": "Anomaly"}

TS_FMT = "%Y-%m-%d %H:%M:%S"
_NS = 1_000_000_000


def _naive(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series, utc=True)
    return ts.dt.tz_convert(None)


# -- labels -----------------------------------------------------------------

_CACHE_LOCK = threading.Lock()
_CACHE: Dict[tuple, pd.DataFrame] = {}


def load_labels(labels_csv: Path, types_csv: Path, target_channels: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Label rows (ID, Channel, StartTime, EndTime) joined with their category/class.

    Cached until either file changes. Rows on non-target channels are dropped.
    """
    labels_csv, types_csv = Path(labels_csv), Path(types_csv)
    targets = tuple(sorted(target_channels)) if target_channels else None
    key = (str(labels_csv), labels_csv.stat().st_mtime_ns, str(types_csv),
           types_csv.stat().st_mtime_ns if types_csv.is_file() else 0, targets)
    with _CACHE_LOCK:
        if key in _CACHE:
            return _CACHE[key]

    df = pd.read_csv(labels_csv)
    missing = {"ID", "Channel", "StartTime", "EndTime"} - set(df.columns)
    if missing:
        raise ValueError(f"{labels_csv.name} lacks columns: {', '.join(sorted(missing))}")
    df["StartTime"] = _naive(df["StartTime"])
    df["EndTime"] = _naive(df["EndTime"])
    if types_csv.is_file():
        types = pd.read_csv(types_csv)
        keep = [c for c in ("ID", "Class", "Subclass", "Category") if c in types.columns]
        df = df.merge(types[keep], on="ID", how="left")
    for col in ("Class", "Subclass", "Category"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("")
    if targets:
        df = df[df["Channel"].isin(targets)]
    df = df.reset_index(drop=True)
    with _CACHE_LOCK:
        _CACHE.clear()
        _CACHE[key] = df
    return df


def lab_reference(lab_csv: Path, scope: str) -> Optional[dict]:
    """The offline lab run's event-wise numbers for the whole test period, if saved."""
    try:
        row = pd.read_csv(lab_csv).iloc[0]
        prefix = _LAB_PREFIX[scope]
        recall = float(row[f"{prefix}_EW_recall"])
        alarming = float(row[f"{prefix}_alarming_precision"])
    except (OSError, KeyError, IndexError, ValueError):
        return None
    frac = fractions.Fraction(recall).limit_denominator(500)
    return {
        "recall": recall,
        "detected": frac.numerator,
        "labels": frac.denominator,
        "alarming_precision": alarming,
        "ew_precision": float(row.get(f"{prefix}_EW_precision", float("nan"))),
        "period": "2007-01-01 to 2014-01-01 (whole test file, offline)",
    }


# -- interval helpers ---------------------------------------------------------

def _merge(periods: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out: List[List[int]] = []
    for s, e in sorted(periods):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def _covered(s: int, e: int, merged: Sequence[Tuple[int, int]]) -> int:
    """Nanoseconds of [s, e] inside the merged periods."""
    total = 0
    for a, b in merged:
        if b <= s:
            continue
        if a >= e:
            break
        total += min(b, e) - max(a, s)
    return total


def _ns(values) -> np.ndarray:
    return pd.to_datetime(pd.Series(values)).values.astype("datetime64[ns]").astype(np.int64)


def _fmt(ns: int) -> str:
    return pd.Timestamp(int(ns)).strftime(TS_FMT)


# -- evaluation ---------------------------------------------------------------

def evaluate(
    labels: pd.DataFrame,
    events: List[dict],
    segments: List[dict],
    coverage: List[dict],
    scope: str = "all",
) -> dict:
    """Compare monitor events with labels over the watched periods.

    ``events``: rows of the events table (oldest first). ``segments``: rows from
    ``EventStore.all_segments``. ``coverage``: watched periods (start_ts/end_ts).
    """
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {', '.join(SCOPES)}")
    scope_label, categories = SCOPES[scope]
    lab = labels[labels["Category"].isin(categories)]

    merged = _merge([(int(a), int(b)) for a, b in zip(_ns([c["start_ts"] for c in coverage]),
                                                    _ns([c["end_ts"] for c in coverage]))]) if coverage else []
    watched_ns = sum(b - a for a, b in merged)
    newest = merged[-1][1] if merged else None
    settled_until = newest - SETTLE.value if newest is not None else None

    # Segments as arrays
    if segments:
        seg_s = _ns([s["start_ts"] for s in segments])
        seg_e = _ns([s["end_ts"] for s in segments])
        seg_ev = np.array([int(s["event_id"]) for s in segments])
        seg_ch = np.array([s["channel"] for s in segments], dtype=object)
        seg_ev_start = _ns([s["event_start"] for s in segments])
    else:
        seg_s = seg_e = seg_ev = seg_ev_start = np.empty(0, dtype=np.int64)
        seg_ch = np.empty(0, dtype=object)
    seg_hit = np.zeros(len(seg_s), dtype=bool)

    lab_s = _ns(lab["StartTime"]) if len(lab) else np.empty(0, dtype=np.int64)
    lab_e = _ns(lab["EndTime"]) if len(lab) else np.empty(0, dtype=np.int64)

    rows: List[dict] = []
    redundant = 0
    outside = 0
    # Positions of each ID's rows, in order of first start
    for aid, idx in lab.groupby("ID", sort=False).indices.items():
        s_arr, e_arr = lab_s[idx], lab_e[idx]
        span_s, span_e = int(s_arr.min()), int(e_arr.max())
        hits_ev: set = set()
        first_start: Optional[int] = None
        channel_match = False
        chans = lab["Channel"].values[idx]
        # Each distinct (start, end) interval of this ID; channels sharing it count once.
        per_interval: Dict[Tuple[int, int], set] = {}
        for s, e, ch in zip(s_arr, e_arr, chans):
            m = (seg_s <= e) & (seg_e >= s)
            if not m.any():
                per_interval.setdefault((int(s), int(e)), set())
                continue
            seg_hit |= m
            evs = set(seg_ev[m].tolist())
            per_interval.setdefault((int(s), int(e)), set()).update(evs)
            hits_ev |= evs
            fs = int(seg_ev_start[m].min())
            first_start = fs if first_start is None else min(first_start, fs)
            if (seg_ch[m] == ch).any():
                channel_match = True

        cov = _covered(span_s, span_e, merged) if span_e > span_s else (
            1 if any(a <= span_s <= b for a, b in merged) else 0)
        if not cov and not hits_ev:
            outside += 1
            continue
        span_len = max(span_e - span_s, 1)
        fraction = 1.0 if span_e == span_s else min(1.0, cov / span_len)

        if hits_ev:
            status = "detected"
            redundant += sum(max(0, len(v) - 1) for v in per_interval.values())
        elif settled_until is None or span_e > settled_until:
            status = "pending"
        else:
            status = "missed"

        first = lab.iloc[idx[0]]
        rows.append({
            "id": str(aid),
            "category": first["Category"],
            "class": first["Class"],
            "subclass": first["Subclass"],
            "start": _fmt(span_s),
            "end": _fmt(span_e),
            "duration_s": (span_e - span_s) / _NS,
            "channels": sorted(set(chans.tolist()), key=lambda c: (len(c), c)),
            "status": status,
            "watched_fraction": round(fraction, 3),
            "partly_watched": fraction < 0.999,
            "event_ids": sorted(hits_ev),
            "delay_s": (first_start - span_s) / _NS if first_start is not None else None,
            "channel_match": channel_match if hits_ev else None,
        })
    rows.sort(key=lambda r: r["start"])

    hit_events = set(seg_ev[seg_hit].tolist())
    false_alarms = [e for e in events if e["id"] not in hit_events]

    detected = sum(r["status"] == "detected" for r in rows)
    missed = sum(r["status"] == "missed" for r in rows)
    pending = sum(r["status"] == "pending" for r in rows)
    delays = [r["delay_s"] for r in rows if r["delay_s"] is not None]
    n_events = len(events)
    matched_events = n_events - len(false_alarms)

    def ratio(a: int, b: int) -> Optional[float]:
        return a / b if b else None

    recall = ratio(detected, detected + missed)
    precision = ratio(matched_events, n_events)
    f05 = None
    if recall is not None and precision is not None and (recall + precision) > 0:
        f05 = 1.25 * precision * recall / (0.25 * precision + recall)

    by_cat = []
    for cat in categories:
        sub = [r for r in rows if r["category"] == cat]
        by_cat.append({
            "category": cat,
            "labels": len(sub),
            "detected": sum(r["status"] == "detected" for r in sub),
            "missed": sum(r["status"] == "missed" for r in sub),
            "pending": sum(r["status"] == "pending" for r in sub),
        })

    return {
        "available": True,
        "scope": scope,
        "scope_label": scope_label,
        "coverage": {
            "periods": len(merged),
            "watched_s": watched_ns / _NS,
            "first": _fmt(merged[0][0]) if merged else None,
            "last": _fmt(newest) if newest is not None else None,
            "settled_until": _fmt(settled_until) if settled_until is not None else None,
        },
        "summary": {
            "labels": len(rows),
            "detected": detected,
            "missed": missed,
            "pending": pending,
            "partly_watched": sum(r["partly_watched"] for r in rows),
            "outside_watched": outside,
            "events": n_events,
            "matched_events": matched_events,
            "false_alarms": len(false_alarms),
            "redundant": redundant,
            "recall": recall,
            "precision": precision,
            "f0_5": f05,
            "alarming_precision": ratio(detected, detected + redundant),
            "channel_match": sum(bool(r["channel_match"]) for r in rows),
            "median_delay_s": float(np.median(delays)) if delays else None,
            "early": sum(d < 0 for d in delays),
            "late": sum(d >= 0 for d in delays),
        },
        "by_category": by_cat,
        "labels": rows,
        "false_alarms": [
            {k: e[k] for k in ("id", "start_ts", "end_ts", "duration_s", "channels", "severity", "status", "summary")}
            for e in false_alarms
        ],
    }
