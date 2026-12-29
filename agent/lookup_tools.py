"""Exact lookups over structured knowledge tables (not RAG).

channels.csv and anomaly_types.csv are tables; "which channels are in
subsystem 6?" needs every row, not the five most similar ones.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Optional

import pandas as pd

import config

ANOMALY_TYPES_CSV = config.ROOT / "knowledge" / "anomaly_types.csv"
MAX_ROWS = 80


@lru_cache(maxsize=1)
def _channels() -> pd.DataFrame:
    return pd.read_csv(config.CHANNELS_CSV)


@lru_cache(maxsize=1)
def _anomaly_types() -> pd.DataFrame:
    return pd.read_csv(ANOMALY_TYPES_CSV)


def _num(value, prefix: str) -> Optional[str]:
    if value in (None, ""):
        return None
    m = re.search(r"(\d+)", str(value))
    return f"{prefix}_{int(m.group(1))}" if m else None


def _table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def lookup_channels_text(channel: Optional[str] = None, subsystem: Optional[str] = None,
                         targets_only: bool = False) -> str:
    df = _channels()
    ch, sub = _num(channel, "channel"), _num(subsystem, "subsystem")
    sel = df
    if ch:
        sel = sel[sel["Channel"] == ch]
    if sub:
        sel = sel[sel["Subsystem"] == sub]
    if targets_only:
        sel = sel[sel["Target"] == "YES"]
    n_t = int((sel["Target"] == "YES").sum())
    head = [
        "ESA Mission1 channel table (names are anonymised by ESA).",
        "Target = YES means the model forecasts and monitors the channel; other channels are inputs only.",
        f"Matching channels: {len(sel)} ({n_t} monitored targets).",
    ]
    if sel.empty:
        return "\n".join(head + ["No channel matches."])
    if not ch and not sub and not targets_only:
        summary = df.groupby("Subsystem").agg(channels=("Channel", "count"),
                                              targets=("Target", lambda s: int((s == "YES").sum())))
        summary = summary.reset_index().sort_values("Subsystem", key=lambda s: s.str.len() * 1000 + s.str.extract(r"(\d+)")[0].astype(int))
        return "\n".join(head + ["Per subsystem:", _table(summary)])
    shown = sel.head(MAX_ROWS)
    out = head + [_table(shown)]
    if len(sel) > MAX_ROWS:
        out.append(f"(first {MAX_ROWS} of {len(sel)} shown)")
    return "\n".join(out)


def lookup_anomaly_types_text(anomaly_id: Optional[str] = None, anomaly_class: Optional[str] = None,
                              category: Optional[str] = None) -> str:
    df = _anomaly_types()
    sel = df
    aid, cls = _num(anomaly_id, "id"), _num(anomaly_class, "class")
    if aid:
        sel = sel[sel["ID"] == aid]
    if cls:
        sel = sel[sel["Class"] == cls]
    if category:
        sel = sel[sel["Category"].str.lower().str.contains(str(category).lower().strip())]
    head = [
        "ESA Mission1 annotated anomaly catalogue (types only; times are used only in the Evaluation view).",
        f"Matching entries: {len(sel)} of {len(df)}.",
    ]
    if sel.empty:
        return "\n".join(head + ["No entry matches."])
    if not (aid or cls):
        parts = [f"{col}: " + ", ".join(f"{k} {v}" for k, v in sel[col].value_counts().items())
                 for col in ("Category", "Dimensionality", "Locality", "Length")]
        out = head + parts
        if len(sel) <= 20:
            out.append(_table(sel))
        return "\n".join(out)
    return "\n".join(head + [_table(sel.head(MAX_ROWS))])
