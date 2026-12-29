"""Multi-agent routing regression (no LLM, no Telemanom).

Guards the Router contract: one specialist per turn, and each specialist
only owns its tool.
"""
from __future__ import annotations

import pytest

import multi_agent


# (question, expected agent)
ROUTING_CASES = [
    # Knowledge: docs / model facts
    ("What is the look-back window size?", "knowledge"),
    ("How many input and target channels does the model use?", "knowledge"),
    ("How does Telemanom smooth errors?", "knowledge"),
    ("How does the model detect anomalies?", "knowledge"),
    ("What anomaly types are in the ESA dataset?", "knowledge"),
    # Monitor: detected events, counts, times, status
    ("How many anomalies, the model predicted today", "monitor"),
    ("How many anomalies were there on 2010-06-21 and at what times?", "monitor"),
    ("Anything abnormal in the last 6 hours?", "monitor"),
    ("What is happening right now?", "monitor"),
    ("Tell me about event #111", "monitor"),
    ("Give me yesterday's summary", "monitor"),
    ("Which subsystems had alarms on 22 June?", "monitor"),
    ("What is the latest anomaly?", "monitor"),
    ("Were there any high severity events?", "monitor"),
]


@pytest.mark.parametrize("question,expected", ROUTING_CASES)
def test_heuristic_route(question: str, expected: str):
    """Keyword fallback must agree with the intended specialist."""
    assert multi_agent.heuristic_route(question) == expected


def test_heuristic_route_defaults_to_knowledge():
    assert multi_agent.heuristic_route("") == "knowledge"
    assert multi_agent.heuristic_route("hello") == "knowledge"
    assert multi_agent.heuristic_route("tell me about this project") == "knowledge"


def test_specialist_rules_name_their_tools():
    knowledge_rules = multi_agent.KNOWLEDGE_RULES.lower()
    assert "retrieve_knowledge" in knowledge_rules
    monitor_rules = multi_agent.MONITOR_RULES
    for name in ("query_anomalies", "explain_event", "system_status", "daily_summary"):
        assert name in monitor_rules
    assert "not monitored" in monitor_rules


def test_route_labels_are_human_readable():
    assert multi_agent.describe_route("knowledge") == "Knowledge agent"
    assert multi_agent.describe_route("monitor") == "Monitor agent"


def test_tool_set_has_no_csv_scoring():
    """Telemetry comes from the live monitor; no tool takes a CSV."""
    from lc_tools import KNOWLEDGE_TOOL_NAMES, MONITOR_TOOL_NAMES, build_langchain_tools

    names = sorted(t.name for t in build_langchain_tools())
    assert names == sorted([*KNOWLEDGE_TOOL_NAMES, *MONITOR_TOOL_NAMES])
    for tool in build_langchain_tools():
        assert "csv" not in str(tool.args).lower()


def test_prompts_carry_the_mission_clock(monkeypatch):
    monkeypatch.setattr(multi_agent, "mission_clock_line", lambda: "Current mission time: 2010-06-22 19:47")
    prompt = multi_agent._prompt_for("Monitor", multi_agent.MONITOR_RULES)
    system = prompt({"messages": []})[0].content
    assert "Current mission time: 2010-06-22 19:47" in system
