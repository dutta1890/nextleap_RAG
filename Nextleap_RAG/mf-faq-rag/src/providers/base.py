"""LLM provider abstraction (architecture.md §9)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class LLMResponse:
    text: str
    model: str
    latency_ms: float
    tokens_in: int | None = None
    tokens_out: int | None = None
    finish_reason: str | None = None


@runtime_checkable
class LLMProvider(Protocol):
    name: str

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        max_tokens: int,
        json_schema: dict | None = None,
    ) -> LLMResponse: ...


def available_providers() -> list[str]:
    """Provider names whose API key is present in the environment."""
    import os

    names = []
    for env, name in [
        ("GROQ_API_KEY", "groq"),
        ("GEMINI_API_KEY", "gemini"),
        ("OPENAI_API_KEY", "openai"),
        ("ANTHROPIC_API_KEY", "anthropic"),
        ("MISTRAL_API_KEY", "mistral"),
    ]:
        if os.environ.get(env):
            names.append(name)
    return names
