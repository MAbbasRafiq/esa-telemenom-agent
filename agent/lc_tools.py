"""LangChain tool wrappers for the multi-agent graph.

- retrieve_knowledge (tools.py): documents via FAISS (built-in + uploaded).
- lookup_channels / lookup_anomaly_types (lookup_tools.py): exact table lookups.
- query_anomalies / explain_event / system_status / daily_summary
  (monitor_tools.py): exact counts and times from the live monitor's event
  database. Telemetry is never uploaded; it arrives through the monitor.

Contracts: docs/TOOL_CONTRACTS.md. Long observations are trimmed for the
LLM's token budget.
"""
from __future__ import annotations

from typing import Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

import lookup_tools as lt
import monitor_tools as mt
from tools import tool_retrieve_knowledge

# Cap tool text fed back into the LLM (Groq free/dev TPM is tight).
MAX_OBSERVATION_CHARS = 3500
MONITOR_TOOL_NAMES = ("query_anomalies", "explain_event", "system_status", "daily_summary")
KNOWLEDGE_TOOL_NAMES = ("retrieve_knowledge", "lookup_channels", "lookup_anomaly_types")


def trim_observation(text: str, limit: int = MAX_OBSERVATION_CHARS) -> str:
    """Shorten long tool output before it hits the LLM context."""
    if text is None:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit] + "\n…[truncated for context limit]"


class RetrieveArgs(BaseModel):
    query: str = Field(..., description="Search query over lab knowledge")
    k: int = Field(default=5, description="Top-k chunks (1–8)")


class LookupChannelsArgs(BaseModel):
    channel: Optional[str] = Field(default=None, description="One channel, e.g. '17'.")
    subsystem: Optional[str] = Field(default=None, description="All channels of a subsystem, e.g. '6'.")
    targets_only: bool = Field(default=False, description="Only channels the model monitors (Target=YES).")


class LookupAnomalyTypesArgs(BaseModel):
    anomaly_id: Optional[str] = Field(default=None, description="Catalogue id, e.g. 'id_145' or '145'.")
    anomaly_class: Optional[str] = Field(default=None, description="Class, e.g. 'class_22'.")
    category: Optional[str] = Field(default=None, description="Anomaly | Rare Event | Communication Gap")


class QueryAnomaliesArgs(BaseModel):
    day: Optional[str] = Field(
        default=None,
        description="One mission day: 'today', 'yesterday', '3 days ago' or YYYY-MM-DD.",
    )
    start: Optional[str] = Field(default=None, description="Period start, YYYY-MM-DD HH:MM (mission time).")
    end: Optional[str] = Field(default=None, description="Period end, YYYY-MM-DD HH:MM (mission time).")
    last_hours: Optional[float] = Field(default=None, description="The last N hours up to the mission clock.")
    channel: Optional[str] = Field(default=None, description="Only events on this channel, e.g. '17'.")
    subsystem: Optional[str] = Field(default=None, description="Only events in this subsystem, e.g. '6'.")
    min_severity: Optional[str] = Field(
        default=None, description="low | medium | high: only events this severe or worse."
    )


class ExplainEventArgs(BaseModel):
    event_id: int = Field(..., description="Event number, e.g. 111 for '#111'.")


class DailySummaryArgs(BaseModel):
    day: Optional[str] = Field(default="today", description="'today', 'yesterday' or YYYY-MM-DD.")


def _run(name: str, fn, done: str, **kwargs) -> str:
    from progress import report_progress

    report_progress(f"Tool: {name}")
    try:
        out = fn(**kwargs)
    except Exception as exc:  # keep the chat alive; the LLM reports the problem
        out = f"{name} failed: {type(exc).__name__}: {exc}"
    report_progress(done)
    return trim_observation(out)


def _retrieve(query: str, k: int = 5) -> str:
    return _run("retrieve_knowledge", tool_retrieve_knowledge, "Knowledge search done — reasoning…",
                query=query, k=k)


def _lookup_channels(**kwargs) -> str:
    return _run("lookup_channels", lt.lookup_channels_text, "Channel table read — writing answer…", **kwargs)


def _lookup_anomaly_types(**kwargs) -> str:
    return _run("lookup_anomaly_types", lt.lookup_anomaly_types_text, "Catalogue read — writing answer…",
                **kwargs)


def _query_anomalies(**kwargs) -> str:
    return _run("query_anomalies", mt.tool_query_anomalies, "Event database read — writing answer…", **kwargs)


def _explain_event(event_id: int) -> str:
    return _run("explain_event", mt.tool_explain_event, "Event loaded — writing answer…", event_id=event_id)


def _system_status() -> str:
    return _run("system_status", mt.tool_system_status, "Status read — writing answer…")


def _daily_summary(day: Optional[str] = "today") -> str:
    return _run("daily_summary", mt.tool_daily_summary, "Summary ready — writing answer…", day=day)


def build_langchain_tools() -> list[StructuredTool]:
    """All tools; multi_agent.py hands each specialist its own subset."""
    return [
        StructuredTool.from_function(
            func=_retrieve,
            name="retrieve_knowledge",
            description=(
                "Search the knowledge-base documents (how Telemanom works, operator guide, the "
                "ESA-ADB paper, model card, lab results, uploaded procedures). Each result names "
                "its source document. Keep k between 1 and 8."
            ),
            args_schema=RetrieveArgs,
        ),
        StructuredTool.from_function(
            func=_lookup_channels,
            name="lookup_channels",
            description=(
                "Exact channel table: which channels belong to a subsystem, a channel's subsystem, "
                "unit group, and whether the model monitors it. No arguments = per-subsystem counts."
            ),
            args_schema=LookupChannelsArgs,
        ),
        StructuredTool.from_function(
            func=_lookup_anomaly_types,
            name="lookup_anomaly_types",
            description=(
                "ESA's catalogue of annotated anomaly types (category, class, dimensionality, "
                "locality, length). No arguments = counts per category."
            ),
            args_schema=LookupAnomalyTypesArgs,
        ),
        StructuredTool.from_function(
            func=_query_anomalies,
            name="query_anomalies",
            description=(
                "Count and list anomalies the live monitor detected, for a day, a time range or the "
                "last N hours (mission time), optionally for one channel / subsystem / minimum "
                "severity. Returns exact counts, start/end times and how much of the period was "
                "monitored. Use one period argument: day, start/end or last_hours."
            ),
            args_schema=QueryAnomaliesArgs,
        ),
        StructuredTool.from_function(
            func=_explain_event,
            name="explain_event",
            description=(
                "Details of one anomaly event by number: times, severity and why, channels with "
                "their own alarm periods, neighbouring events."
            ),
            args_schema=ExplainEventArgs,
        ),
        StructuredTool.from_function(
            func=_system_status,
            name="system_status",
            description=(
                "Right now: is anything abnormal, which anomaly is in progress, the last 24 hours "
                "in brief, replay state and speed, what period has been monitored."
            ),
        ),
        StructuredTool.from_function(
            func=_daily_summary,
            name="daily_summary",
            description=(
                "Summary of one mission day: counts by severity, comparison with the previous day, "
                "longest and widest events, subsystems and channels most involved."
            ),
            args_schema=DailySummaryArgs,
        ),
    ]
