#!/usr/bin/env python3
"""ESA Telemanom agent — CLI entrypoint.

Asks the same multi-agent assistant as the UI (Router → Knowledge | Monitor →
Verifier). Monitor answers come from the live monitor's event database
(data/monitor.sqlite), so run the API or `python -m monitor.cli` first.

Examples (from agent/ folder, conda env esa-agent):

  python agent.py "What is the window size?"
  python agent.py "How many anomalies were detected yesterday, and when?"
"""
from __future__ import annotations

import argparse

# config first: sys.path + .env
import config  # noqa: F401
from llm import run_agent


def print_agent_result(result: dict, question: str) -> None:
    """Print provider, tool steps, and final answer to the terminal."""
    print(f"=== Route: {result.get('routed_to') or '?'} ===")
    print(f"Provider: {result['provider']}")
    print(f"Model:    {result['model']}")
    print(f"\nQuestion: {question}\n")

    for step in result["tool_steps"]:
        print(f"Thought/Action: `{step['tool']}` {step['args']}")
        obs = step["observation"]
        # Keep terminal output readable for long tool output.
        if len(obs) <= 1800:
            preview = obs
        else:
            preview = obs[:1800] + "…"
        print("Observation:\n", preview, "\n", sep="")

    print("Final answer:")
    print(result["final_answer"])


def main() -> None:
    """Parse CLI args and run the agent."""
    parser = argparse.ArgumentParser(
        description="ESA Telemanom assistant: knowledge + live monitor events (CLI)"
    )
    parser.add_argument("question", help="User question")
    parser.add_argument("-k", type=int, default=5, help="Default RAG top-k (max 8)")
    parser.add_argument("--model", default=None, help="Optional LLM model override")
    args = parser.parse_args()

    result = run_agent(args.question, k=args.k, model=args.model)
    print_agent_result(result, question=args.question)
    if result.get("unverified_claims"):
        print("\nNot found in tool output:", ", ".join(result["unverified_claims"]))


if __name__ == "__main__":
    main()
