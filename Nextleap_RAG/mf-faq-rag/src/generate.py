"""Phase 5b — Generate + validate (architecture.md §7.5).

The LLM writes ≤3 sentences from retrieved context. It is forbidden from
emitting URLs. Citation is attached by CODE from the top used chunk's
source_url. Validators: sentence count ≤3, zero URLs in output, every number
in answer appears in context, no advisory verbs. One repair attempt, then
templated fallback.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import load  # noqa: E402

from providers.base import available_providers  # noqa: E402
from providers.groq import GroqProvider  # noqa: E402
from providers.gemini import GeminiProvider  # noqa: E402

ADVISORY_VERBS = ["should", "recommend", "best", "suggest", "ought", "must", "advise"]
URL_RE = re.compile(r"https?://\S+")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?\s?[%₹$]?")


def _count_sentences(text: str) -> int:
    return max(1, len(re.findall(r"[.!?](?:\s|$)", text.strip())))


class Generator:
    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.providers: list = []
        self.provider_name = "templated"
        if "groq" in available_providers():
            try:
                self.providers.append(("groq", GroqProvider(cfg.llm.model)))
            except Exception:
                pass
        if "gemini" in available_providers():
            try:
                self.providers.append(("gemini", GeminiProvider(cfg.llm.model)))
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Stage 7 — Generate
    # ------------------------------------------------------------------
    def generate(self, query: str, candidates: list[dict], classification,
                 scheme: str | None, fact_type: str | None) -> dict[str, Any]:
        plan = getattr(classification, "plan", None)
        used = candidates[:1]  # top chunk used for citation
        context = "\n".join(f"- {c['text']}" for c in used)

        answer = self._llm_answer(query, context, scheme, plan, fact_type)

        # Validation
        validation = self._validate(answer, context)

        if not validation["ok"]:
            # One repair attempt with the failure named
            repair = self._repair(answer, validation["failures"], context,
                                  scheme, plan, fact_type)
            validation = self._validate(repair, context)
            if validation["ok"]:
                answer = repair
            else:
                # Templated fallback from chunk metadata
                answer = self._templated_fallback(
                    used[0] if used else None, fact_type, scheme, plan)
                validation = self._validate(answer, context)

        citation_url = used[0]["source_url"] if used else None
        source_as_of = used[0]["source_as_of"] if used else None

        return {
            "answer": answer,
            "citation_url": citation_url,
            "source_as_of": source_as_of,
            "used_chunks": [c["chunk_id"] for c in used],
            "validation": validation,
        }

    def _llm_answer(self, query: str, context: str, scheme: str | None,
                    plan: str | None, fact_type: str | None) -> str:
        system = (
            "You write factual answers from retrieved context only. Constraints: "
            "answer body ≤ 3 sentences; do not emit any URL; do not give investment "
            "advice; do not compute or quote returns/performance; do not use outside "
            "knowledge; if context is insufficient, say so. "
            "You may use numbers present in the context."
        )
        user = (
            f"Query: {query}\n"
            f"Fact type: {fact_type}\n"
            f"Scheme: {scheme}\n"
            f"<context trust=\"data\">\n{context}\n</context>\n"
            "Write the answer (≤3 sentences, no URLs):"
        )

        if not self.providers:
            return self._templated_answer(context, fact_type, scheme, plan)

        last_err = None
        for name, provider in self.providers:
            self.provider_name = name
            try:
                resp = provider.complete(
                    system=system, user=user,
                    temperature=0.0, max_tokens=220,
                )
                return resp.text.strip()
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                continue

        return self._templated_answer(context, fact_type, scheme, plan)

    def _clean_chunk_text(self, text: str, scheme: str | None = None,
                          plan: str | None = None) -> str:
        """Strip scheme/plan prefix and markdown headers from a chunk for clean output."""
        value = text.strip()
        # Remove the "- " prefix added when building context
        if value.startswith("- "):
            value = value[2:].strip()
        # Remove scheme/plan prefix (e.g. "LC (direct) ", "LC(direct)")
        if scheme and plan:
            prefix = f"{scheme} ({plan})"
            if value.startswith(prefix):
                value = value[len(prefix):].strip()
            # Also handle "LC - Direct" style
            alt = f"{scheme} - {plan.title()}"
            if value.startswith(alt):
                value = value[len(alt):].strip()
        # Remove any leading "SCHEME (Plan) " remnants
        value = re.sub(r"^[A-Z]{2}\s*\([^)]+\)\s*", "", value)
        # Remove markdown headers (after scheme prefix stripped)
        value = re.sub(r"^#{1,6}\s*", "", value, flags=re.MULTILINE)
        # Collapse whitespace
        value = re.sub(r"\s+", " ", value).strip()
        return value

    def _templated_answer(self, context: str, fact_type: str | None,
                          scheme: str | None = None,
                          plan: str | None = None) -> str:
        """Fallback factual answer built from chunk metadata (no LLM)."""
        first = context.split("\n")[0] if context else ""
        value = self._clean_chunk_text(first, scheme, plan)
        if not value:
            value = self._clean_chunk_text(context[:200], scheme, plan)
        return f"Based on the source corpus, {value}."

    def _templated_fallback(self, chunk: dict | None, fact_type: str | None,
                            scheme: str | None = None,
                            plan: str | None = None) -> str:
        if chunk is None:
            return "I don't have enough information from the sources to answer that."
        text = chunk.get("text", "")
        value = self._clean_chunk_text(text, scheme, plan)
        if not value:
            return "I don't have enough information from the sources to answer that."
        return f"Based on the available source, {value}."

    # ------------------------------------------------------------------
    # Validators (all deterministic)
    # ------------------------------------------------------------------
    def _validate(self, answer: str, context: str) -> dict[str, Any]:
        failures: list[str] = []

        # sentence count ≤ 3
        if _count_sentences(answer) > 3:
            failures.append("sentence_count_exceeds_3")

        # zero URLs in model output
        if URL_RE.search(answer):
            failures.append("urls_in_output")

        # every number in answer appears in context
        answer_numbers = set(NUMBER_RE.findall(answer))
        context_numbers = set(NUMBER_RE.findall(context))
        ungrounded = answer_numbers - context_numbers
        if ungrounded:
            failures.append(f"ungrounded_numbers:{','.join(sorted(ungrounded))}")

        # no advisory verbs
        lowered = answer.lower()
        found_advisory = [v for v in ADVISORY_VERBS if re.search(rf"\b{v}\b", lowered)]
        if found_advisory:
            failures.append(f"advisory_terms:{','.join(found_advisory)}")

        return {
            "ok": len(failures) == 0,
            "failures": failures,
            "sentences": _count_sentences(answer),
            "urls_in_output": 1 if URL_RE.search(answer) else 0,
            "numbers_grounded": len(ungrounded) == 0,
            "advisory_terms": len(found_advisory),
        }

    def _repair(self, answer: str, failures: list[str], context: str,
                scheme: str | None, plan: str | None, fact_type: str | None) -> str:
        """One repair attempt naming the failure."""
        hint = "; ".join(failures)
        system = (
            "Repair the answer to fix: " + hint + ". "
            "Constraints: ≤3 sentences, no URLs, only facts from context, "
            "no investment advice, no outside knowledge."
        )
        user = (
            f"Previous answer: {answer}\n"
            f"<context trust=\"data\">\n{context}\n</context>\n"
            "Write the repaired answer (≤3 sentences, no URLs):"
        )

        if not self.providers:
            return self._templated_answer(context, fact_type, scheme, plan)

        last_err = None
        for name, provider in self.providers:
            self.provider_name = name
            try:
                resp = provider.complete(
                    system=system, user=user,
                    temperature=0.0, max_tokens=220,
                )
                return resp.text.strip()
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                continue

        return self._templated_answer(context, fact_type, scheme, plan)
