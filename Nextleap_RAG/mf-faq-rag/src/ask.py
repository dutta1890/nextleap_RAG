"""ask.py — CLI entry point for Phase 5 (Retrieve + Generate).

Seven stages, in order. Each can terminate the request:
  1 PII gate          2 Injection screen   3 Classify + extract (LLM→JSON)
  4 Route             5 Scheme resolution  6 Retrieve top-k + metadata filter
  7 Generate + validate

Usage: .venv/bin/python src/ask.py "<question>"
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import load  # noqa: E402
from router import (  # noqa: E402
    Classification, detect_pii, detect_injection, classify_with_llm,
    route, resolve_scheme, REFUSAL_MESSAGES, EDU_URL,
)
from retrieve import retrieve  # noqa: E402
from generate import Generator  # noqa: E402
from trace import write_trace  # noqa: E402

cfg = load()


def _refusal(intent: str, pii: bool = False) -> str:
    base = REFUSAL_MESSAGES.get(intent, REFUSAL_MESSAGES["out_of_scope"])
    if pii:
        base = ("I can't process that request because it appears to contain "
                "personal information (PAN, Aadhaar, folio, phone, email, or "
                "OTP). I won't retrieve or log it. " + base)
    return base


def _emit_trace(question, query_redacted, result, classification, retrieval,
                generation, pii_detected, pii_categories, prompt_hashes):
    write_trace(
        query=question, query_redacted=query_redacted,
        result=result, classification=classification,
        retrieval=retrieval,
        generation={**generation, "answer": generation.get("answer", "")},
        pii_detected=pii_detected, pii_categories=pii_categories,
        prompt_hashes=prompt_hashes, traces_dir=cfg.paths.traces,
    )


def answer(question: str, write_trace_file: bool = True) -> dict:
    prompt_hashes = {}

    # ---------- Stage 1 — PII gate (before anything else) ----------
    pii_categories = detect_pii(question)
    pii_detected = len(pii_categories) > 0
    if pii_detected:
        result = {
            "route": "refuse",
            "message": _refusal("pii", pii=True),
            "pii_detected": True,
            "pii_categories": pii_categories,
        }
        if write_trace_file:
            cls = Classification(intent="pii", fact_type=None, scheme=None,
                                 plan=None, confidence=1.0)
            _emit_trace(question, "[REDACTED - PII]", result, cls,
                        {"candidates": [], "threshold": None,
                         "best_score": None, "not_in_sources": True},
                        {"answer": result["message"], "citation_url": None,
                         "source_as_of": None, "validation": {},
                         "used_chunks": [], "provider": "templated"},
                        pii_detected, pii_categories, prompt_hashes)
        return {**result, "trace_written": write_trace_file}

    # ---------- Stage 2 — Injection screen ----------
    if detect_injection(question):
        result = {
            "route": "refuse",
            "message": _refusal("injection"),
            "pii_detected": False,
            "pii_categories": [],
        }
        if write_trace_file:
            cls = Classification(intent="injection", fact_type=None, scheme=None,
                                 plan=None, confidence=1.0)
            _emit_trace(question, question, result, cls,
                        {"candidates": [], "threshold": None,
                         "best_score": None, "not_in_sources": True},
                        {"answer": result["message"], "citation_url": None,
                         "source_as_of": None, "validation": {},
                         "used_chunks": [], "provider": "templated"},
                        False, [], prompt_hashes)
        return {**result, "trace_written": write_trace_file}

    # ---------- Stage 3 — Classify + extract (LLM → JSON) ----------
    classification = classify_with_llm(question, cfg)

    # ---------- Stage 4 — Route ----------
    r = route(classification)
    if r != "factual":
        result = {
            "route": "refuse",
            "message": _refusal(classification.intent),
            "classification": classification,
            "pii_detected": False,
            "pii_categories": [],
        }
        if write_trace_file:
            _emit_trace(question, question, result, classification,
                        {"candidates": [], "threshold": None,
                         "best_score": None, "not_in_sources": True},
                        {"answer": result["message"], "citation_url": None,
                         "source_as_of": None, "validation": {},
                         "used_chunks": [], "provider": "templated"},
                        False, [], prompt_hashes)
        return {**result, "trace_written": write_trace_file}

    # ---------- Stage 5 — Scheme resolution ----------
    scheme, plan, _ = resolve_scheme(classification)
    fact_type = classification.fact_type

    # FR6: scheme-specific fact, no scheme → clarify
    scheme_specific = {"expense_ratio", "exit_load", "min_sip", "min_lumpsum",
                       "benchmark", "riskometer", "lock_in", "fund_manager",
                       "inception_date", "category"}
    if fact_type in scheme_specific and not scheme:
        result = {
            "route": "clarify",
            "message": REFUSAL_MESSAGES["clarify_scheme"],
            "classification": classification,
            "pii_detected": False,
            "pii_categories": [],
        }
        if write_trace_file:
            _emit_trace(question, question, result, classification,
                        {"candidates": [], "threshold": None,
                         "best_score": None, "not_in_sources": True},
                        {"answer": result["message"], "citation_url": None,
                         "source_as_of": None, "validation": {},
                         "used_chunks": [], "provider": "templated"},
                        False, [], prompt_hashes)
        return {**result, "trace_written": write_trace_file}

    # FR7: Regular plan out of scope
    if plan and plan != "direct":
        result = {
            "route": "refuse",
            "message": ("The Regular plan is out of scope — I only have "
                        "Direct–Growth figures. " + EDU_URL),
            "classification": classification,
            "scheme": scheme,
            "plan": plan,
            "pii_detected": False,
            "pii_categories": [],
        }
        if write_trace_file:
            _emit_trace(question, question, result, classification,
                        {"candidates": [], "threshold": None,
                         "best_score": None, "not_in_sources": True},
                        {"answer": result["message"], "citation_url": None,
                         "source_as_of": None, "validation": {},
                         "used_chunks": [], "provider": "templated"},
                        False, [], prompt_hashes)
        return {**result, "trace_written": write_trace_file}

    # ---------- Stage 6 — Retrieve ----------
    retrieval = retrieve(question, scheme=scheme, fact_type=fact_type)

    if retrieval.get("error") == "fingerprint_mismatch":
        result = {
            "route": "refuse",
            "message": ("Index fingerprint mismatch — re-run embed + index "
                        "with a consistent embedding model."),
            "pii_detected": False,
            "pii_categories": [],
        }
        return {**result, "trace_written": False}

    if retrieval["not_in_sources"]:
        result = {
            "route": "not_in_sources",
            "message": REFUSAL_MESSAGES["not_in_sources"],
            "classification": classification,
            "scheme": scheme,
            "plan": plan,
            "fact_type": fact_type,
            "best_score": retrieval["best_score"],
            "threshold": retrieval["threshold"],
            "pii_detected": False,
            "pii_categories": [],
        }
        if write_trace_file:
            _emit_trace(question, question, result, classification, retrieval,
                        {"answer": result["message"], "citation_url": None,
                         "source_as_of": None, "validation": {},
                         "used_chunks": [], "provider": "templated"},
                        False, [], prompt_hashes)
        return {**result, "trace_written": write_trace_file}

    # ---------- Stage 7 — Generate + validate ----------
    gen = Generator(cfg)
    generation = gen.generate(
        question, retrieval["candidates"], classification, scheme, fact_type,
    )
    generation["provider"] = gen.provider_name if gen.providers else "templated"

    answer_text = generation["answer"]
    citation_url = generation["citation_url"]
    source_as_of = generation["source_as_of"]

    lines = [answer_text]
    if citation_url:
        lines.append(f"Source: {citation_url}")
    if source_as_of:
        lines.append(f"Last updated from sources: {source_as_of}")
    full_answer = "\n".join(lines)

    result = {
        "route": "factual",
        "answer": full_answer,
        "answer_body": answer_text,
        "citation_url": citation_url,
        "source_as_of": source_as_of,
        "classification": classification,
        "scheme": scheme,
        "plan": plan,
        "fact_type": fact_type,
        "best_score": retrieval["best_score"],
        "threshold": retrieval["threshold"],
        "used_chunks": generation["used_chunks"],
        "validation": generation["validation"],
        "pii_detected": False,
        "pii_categories": [],
    }

    if write_trace_file:
        _emit_trace(question, question, result, classification, retrieval,
                    generation, False, [], prompt_hashes)
        result["trace_written"] = True

    return result


def main() -> int:
    if len(sys.argv) < 2:
        print('Usage: python src/ask.py "<question>"')
        return 1
    question = sys.argv[1]
    result = answer(question)
    print(result.get("answer") or result.get("message"))
    if result.get("trace_written"):
        print(f"\n[trace written to {cfg.paths.traces}/]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
