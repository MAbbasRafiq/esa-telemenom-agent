"""Multi-agent LangGraph: Router → Knowledge | Monitor → Verifier.

- knowledge: lab documents (RAG) — how the model works, channels, results.
- monitor:   the live monitor's event database — how many anomalies, when,
             on which channels, what is happening now.

Every specialist prompt carries the current mission time, so "today" and
"last 6 hours" mean the replayed satellite clock, not the wall clock.
Shared SQLite checkpointer keeps chat memory per thread_id.
"""
from __future__ import annotations

import contextvars
import re
from typing import Annotated, Literal, Sequence, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field

from lc_tools import KNOWLEDGE_TOOL_NAMES, MONITOR_TOOL_NAMES, build_langchain_tools
from monitor_tools import mission_clock_line
from progress import report_progress

# Set by graph.py around each invoke.
ACTIVE_THREAD: contextvars.ContextVar[str] = contextvars.ContextVar(
    "esa_ma_thread",
    default="",
)
ACTIVE_K: contextvars.ContextVar[int] = contextvars.ContextVar(
    "esa_ma_k",
    default=5,
)

RouteName = Literal["knowledge", "monitor"]
ROUTES = ("knowledge", "monitor")
ROUTE_LABELS = {"knowledge": "Knowledge agent", "monitor": "Monitor agent"}


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    route: str
    # Numbers in the answer that this turn's tool output does not support.
    unverified: list[str]


class RouteDecision(BaseModel):
    """Router output: which specialist should handle this user turn."""

    agent: RouteName = Field(
        description=(
            "monitor = anything about detected anomalies/events, counts, times, days, "
            "channels or subsystems behaving abnormally, current status; "
            "knowledge = how the model/system works, documents, definitions"
        )
    )
    reason: str = Field(default="", description="Short why this agent")


def _common_rules() -> str:
    return "\n".join([
        mission_clock_line(),
        "Answer ONLY from tool results. Do not invent numbers, times or physical root causes.",
        "Write for a non-technical operator: plain words, short answer, a small Markdown table "
        "only when listing several events.",
        f"Default retrieve_knowledge k={ACTIVE_K.get()}.",
    ])


def _prompt_for(role: str, role_rules: str):
    """Build a create_react_agent prompt callable for one specialist."""

    def _prompt(state: dict) -> list:
        sys = (
            f"You are the {role} specialist of a satellite anomaly monitoring assistant "
            f"(ESA Mission1 telemetry, Telemanom model).\n"
            f"{role_rules}\n\n"
            f"{_common_rules()}"
        )
        prior = [
            m
            for m in (state.get("messages") or [])
            if not isinstance(m, SystemMessage)
            and getattr(m, "type", None) != "system"
        ]
        return [SystemMessage(content=sys), *prior]

    return _prompt


KNOWLEDGE_RULES = """
You use retrieve_knowledge (documents), lookup_channels (exact channel table) and
lookup_anomaly_types (ESA anomaly-type catalogue).
- Which channels are in a subsystem / is a channel monitored → lookup_channels.
- Kinds of anomalies in the ESA catalogue → lookup_anomaly_types.
- How the model or system works, procedures, the paper, lab results → retrieve_knowledge.
- After a retrieve_knowledge answer, end with "Source:" and the document name(s) you used,
  with the section or page when the result gives one.
- Call retrieve_knowledge once, or twice with a reworded query if the first results miss.
- If the documents do not contain the answer, say so; do not fill gaps from memory.
- ESA channel and subsystem names are anonymised: never say what a subsystem physically is
  unless a document states it for this mission.
Do not report counts or times of detected anomalies; that is the monitor's job.
"""

MONITOR_RULES = """
You use the live monitor tools: query_anomalies, explain_event, system_status, daily_summary.
- "How many / when / which times / on day X / last N hours" → query_anomalies with ONE period
  argument (day, start+end, or last_hours). Pass channel / subsystem / min_severity when asked.
- "Summary / report / digest of a day" → daily_summary.
- "What is happening now / status / is everything OK" → system_status.
- "Tell me about event #N / why" → explain_event.
- Usually one tool call is enough; call another only if the first did not answer the question.
- Quote counts and times exactly as the tool printed them, in mission time.
- Always say which period you counted. If the tool says part of the period was not monitored,
  say so instead of claiming there were no anomalies.
- "Anomalies" are periods where telemetry differed from the model's forecast; never claim a cause.
- Ground-truth labels are not available to you; do not judge whether an event was real.
"""

# --- keyword fallback ------------------------------------------------------------

# Words that tie a question to the monitor's timeline: always the monitor.
_NOW_WORDS = (
    "today", "yesterday", "tonight", "this morning", "this evening", "last night", "right now",
    "currently", "happening", "status", "so far", "last week", "latest", "recent", "summary",
    "digest", "report", "how many",
)
# How-it-works phrasing: the knowledge base, unless tied to the timeline.
_KNOWLEDGE_WORDS = (
    "how does", "how do", "how is", "what is a", "what is the", "explain how", "explain what",
    "window", "lstm", "architecture", "paper", "dataset", "training", "trained",
)
# About detected events in general.
_EVENT_WORDS = ("anomal", "event", "alarm", "alert", "deviat", "incident", "abnormal", "detect", "nominal")
_MONTHS = r"jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"
_TIME_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b|#\d+|\blast \d+ (?:hours?|days?|minutes?)\b|"
    rf"\b\d{{1,2}}(?:st|nd|rd|th)? (?:{_MONTHS})|\b(?:{_MONTHS})[a-z]* \d{{1,2}}\b|\b\d{{1,2}}:\d{{2}}\b"
)
_ABOUT_DATA_RE = re.compile(r"anomaly types?|types? of anomal|kinds? of anomal|anomaly (?:class|categor)")


def heuristic_route(question: str) -> RouteName:
    """Keyword fallback if the router LLM fails or returns junk."""
    t = (question or "").lower()
    if not t.strip():
        return "knowledge"
    timed = bool(_TIME_RE.search(t))
    if _ABOUT_DATA_RE.search(t) and not timed:
        return "knowledge"
    if timed or any(w in t for w in _NOW_WORDS):
        # "How many channels does the model use?" is still a knowledge question.
        if "how many" in t and not timed and not any(w in t for w in _EVENT_WORDS) \
                and not any(w in t for w in _NOW_WORDS if w != "how many"):
            return "knowledge"
        return "monitor"
    if any(w in t for w in _KNOWLEDGE_WORDS):
        return "knowledge"
    if any(w in t for w in _EVENT_WORDS):
        return "monitor"
    return "knowledge"


def _last_user_text(messages: Sequence[BaseMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage) or getattr(msg, "type", None) == "human":
            content = msg.content
            return content if isinstance(content, str) else str(content)
    return ""


ROUTER_PROMPT = (
    "Route the user question to exactly one specialist.\n"
    "- monitor: detected anomalies/events — how many, when, on which day or time, which "
    "channels or subsystems, details of event #N, what is happening now, daily summaries.\n"
    "- knowledge: how the model or system works, definitions, which channels belong to a "
    "subsystem, the ESA dataset, paper or anomaly catalogue, lab results, uploaded documents "
    "and procedures.\n"
    "Questions with a day, a time, 'today', 'yesterday' or an event number go to monitor."
)


def build_multi_agent_graph(llm: ChatOpenAI, checkpointer):
    """Compile Router → specialist → Verifier with durable checkpoints."""
    tools = build_langchain_tools()
    by_name: dict[str, BaseTool] = {t.name: t for t in tools}

    knowledge_agent = create_react_agent(
        model=llm,
        tools=[by_name[n] for n in KNOWLEDGE_TOOL_NAMES],
        prompt=_prompt_for("Knowledge", KNOWLEDGE_RULES),
        name="knowledge_agent",
    )
    monitor_agent = create_react_agent(
        model=llm,
        tools=[by_name[n] for n in MONITOR_TOOL_NAMES],
        prompt=_prompt_for("Monitor", MONITOR_RULES),
        name="monitor_agent",
    )

    router_llm = llm.with_structured_output(RouteDecision)

    def router_node(state: AgentState) -> dict:
        report_progress("Router: choosing specialist…")
        question = _last_user_text(state.get("messages") or [])
        try:
            decision = router_llm.invoke(
                [SystemMessage(content=ROUTER_PROMPT), HumanMessage(content=question or "Hello")]
            )
            agent: RouteName = decision.agent  # type: ignore[assignment]
            reason = (decision.reason or "").strip()
        except Exception:
            agent = heuristic_route(question)
            reason = "heuristic fallback"

        if agent not in ROUTES:
            agent = heuristic_route(question)
            reason = "normalized route"

        report_progress(f"Router → {ROUTE_LABELS[agent]}" + (f" ({reason})" if reason else ""))
        # Clear the previous turn's flags (state is checkpointed per thread).
        return {"route": agent, "unverified": []}

    def verifier_node(state: AgentState) -> dict:
        from verify import verify_messages

        messages = list(state.get("messages") or [])
        flagged = verify_messages(messages)
        if flagged:
            report_progress(f"Check: {len(flagged)} number(s) not found in tool output")
        else:
            report_progress("Check: answer numbers match tool output")
        return {"unverified": flagged}

    def route_edge(state: AgentState) -> str:
        route = state.get("route") or "knowledge"
        return route if route in ROUTES else "knowledge"

    builder = StateGraph(AgentState)
    builder.add_node("router", router_node)
    builder.add_node("knowledge", knowledge_agent)
    builder.add_node("monitor", monitor_agent)
    builder.add_node("verifier", verifier_node)

    builder.add_edge(START, "router")
    builder.add_conditional_edges("router", route_edge, {r: r for r in ROUTES})
    builder.add_edge("knowledge", "verifier")
    builder.add_edge("monitor", "verifier")
    builder.add_edge("verifier", END)

    return builder.compile(checkpointer=checkpointer)


def describe_route(route: str) -> str:
    """Human label for UI / progress."""
    return ROUTE_LABELS.get(route, route or "agent")
