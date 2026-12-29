"""LLM provider setup and the agent entry point.

Uses an OpenAI-compatible client (Groq / Gemini / OpenAI / Ollama).
"""
from __future__ import annotations

import os

# Import config first (sets sys.path + .env).
import config  # noqa: F401

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODEL = "openai/gpt-oss-20b"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_DEFAULT_MODEL = "gemini-2.0-flash"


def resolve_llm_config(model_override: str | None = None) -> tuple[str, str, str]:
    """Pick API key, base URL, and model name from environment variables.

    Priority:
      1. GROQ_API_KEY
      2. GEMINI_API_KEY or GOOGLE_API_KEY
      3. OPENAI_API_KEY / OPENAI_BASE_URL (also works for local Ollama)
    """
    if os.environ.get("GROQ_API_KEY"):
        model_name = (
            model_override
            or os.environ.get("GROQ_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or GROQ_DEFAULT_MODEL
        )
        return os.environ["GROQ_API_KEY"], GROQ_BASE_URL, model_name

    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if gemini_key:
        model_name = (
            model_override
            or os.environ.get("GEMINI_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or GEMINI_DEFAULT_MODEL
        )
        return gemini_key, GEMINI_BASE_URL, model_name

    api_key = os.environ.get("OPENAI_API_KEY", "")
    base_url = os.environ.get("OPENAI_BASE_URL")
    if api_key or base_url:
        if not api_key and base_url:
            # Local Ollama often needs any non-empty key string.
            api_key = "ollama"
        model_name = model_override or os.environ.get("OPENAI_MODEL") or "gpt-4o-mini"
        return api_key, base_url or "https://api.openai.com/v1", model_name

    raise SystemExit(
        "No LLM API key. Set GROQ_API_KEY in esa-telemanom-agent/.env\n"
        "  cp .env.example .env"
    )


def provider_name_from_base_url(base_url: str) -> str:
    """Return a short label for logging (Groq / Gemini / raw URL)."""
    if "groq.com" in base_url:
        return "Groq"
    if "googleapis.com" in base_url:
        return "Gemini"
    return base_url


def run_agent(
    question: str,
    k: int = 5,
    model: str | None = None,
    thread_id: str | None = None,
) -> dict:
    """Run one turn of the LangGraph multi-agent (with per-thread memory).

    Returns dict with: provider, model, tool_steps, final_answer, thread_id,
    routed_to, unverified_claims
    """
    from graph import run_graph_agent
    from session import SESSION_STORE

    tid = thread_id or SESSION_STORE.new_thread_id()
    return run_graph_agent(question, thread_id=tid, k=k, model=model)
