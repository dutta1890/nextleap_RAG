"""Gemini LLM provider adapter."""

from __future__ import annotations

import os
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="google.generativeai")

from providers.base import LLMProvider, LLMResponse

try:  # gemini SDK may be absent
    import google.generativeai as genai  # type: ignore
except Exception:  # pragma: no cover
    genai = None  # type: ignore[assignment]


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, model: str | None = None) -> None:
        if genai is None:
            raise RuntimeError("google-generativeai package not installed")
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not set in environment")
        genai.configure(api_key=api_key)
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-1.5-flash")
        self._model = genai.GenerativeModel(self.model)

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float,
        max_tokens: int,
        json_schema: dict | None = None,
    ) -> LLMResponse:
        # Gemini combines system + user into a single prompt with a system
        # preamble.
        prompt = (f"{system}\n\n{user}".strip() if system else user)

        generation_config = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if json_schema is not None:
            generation_config["response_mime_type"] = "application/json"
            generation_config["response_schema"] = json_schema

        start = time.time()
        resp = self._model.generate_content(
            prompt,
            generation_config=generation_config,
        )
        latency_ms = (time.time() - start) * 1000

        text = getattr(resp, "text", "") or ""
        return LLMResponse(
            text=text,
            model=self.model,
            latency_ms=latency_ms,
            tokens_in=None,
            tokens_out=None,
            finish_reason=None,
        )
