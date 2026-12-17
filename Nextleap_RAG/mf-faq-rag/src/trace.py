"""Trace writing for Phase 5 queries (architecture.md §10)."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import load  # noqa: E402


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def write_trace(query: str, query_redacted: str, result: dict[str, Any],
                classification: Any, retrieval: dict[str, Any],
                generation: dict[str, Any], pii_detected: bool,
                pii_categories: list[str], prompt_hashes: dict[str, str],
                traces_dir: str = "data/traces") -> str:
    """Write one trace JSON per query. Returns query_id."""
    Path(traces_dir).mkdir(parents=True, exist_ok=True)

    ts = _now()
    query_id = f"q_{ts.replace('-','').replace(':','').replace('T','_')}_{hashlib.sha256(query.encode()).hexdigest()[:6]}"

    trace = {
        "query_id": query_id,
        "query_redacted": query_redacted,
        "pii_detected": pii_detected,
        "pii_categories": pii_categories,
        "route": result.get("route"),
        "classification": {
            "intent": classification.intent if classification else None,
            "fact_type": classification.fact_type if classification else None,
            "scheme": classification.scheme if classification else None,
            "plan": classification.plan if classification else None,
            "confidence": classification.confidence if classification else None,
        },
        "candidates": retrieval.get("candidates", []),
        "threshold": retrieval.get("threshold"),
        "best_score": retrieval.get("best_score"),
        "not_in_sources": retrieval.get("not_in_sources"),
        "citation_url": generation.get("citation_url"),
        "source_as_of": generation.get("source_as_of"),
        "llm": {
            "provider": generation.get("provider", "templated"),
            "model": None,
            "latency_ms": None,
        },
        "prompt_hashes": prompt_hashes,
        "validation": generation.get("validation", {}),
        "used_chunks": generation.get("used_chunks", []),
        "answer": generation.get("answer"),
        "created_at": ts,
    }

    out = Path(traces_dir) / f"{query_id}.json"
    out.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
    return query_id
