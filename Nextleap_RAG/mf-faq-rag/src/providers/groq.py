"""Groq LLM provider adapter."""

from __future__ import annotations

import os
import time

from providers.base import LLMProvider, LLMResponse

try:  # groq may be absent in minimal installs
    from groq import Groq  # type: ignore
except Exception:  # pragma: no cover
    Groq = None  # type: ignore[assignment]


class GroqProvider(LLMProvider):
    name = "groq"

    def __init__(self, model: str | None = None) -> None:
        if Groq is None:
            raise RuntimeError("groq package not installed")
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set in environment")
        self._client = Groq(api_key=api_key)
        self.model = model or os.environ.get("GROQ_MODEL", "qwen/qwen3-32b")

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        max_tokens: int,
        json_schema: dict | None = None,
    ) -> LLMResponse:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_schema is not None:
            kwargs["response_format"] = {"type": "json_object"}

        start = time.time()
        resp = self._client.chat.completions.create(**kwargs)
        latency_ms = (time.time() - start) * 1000

        text = resp.choices[0].message.content or ""
        return LLMResponse(
            text=text,
            model=self.model,
            latency_ms=latency_ms,
            tokens_in=getattr(resp.usage, "prompt_tokens", None),
            tokens_out=getattr(resp.usage, "completion_tokens", None),
            finish_reason=getattr(resp.choices[0], "finish_reason", None),
        )
