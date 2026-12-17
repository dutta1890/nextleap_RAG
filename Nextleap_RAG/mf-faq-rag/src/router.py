"""Query pipeline stages 1-5: PII gate, injection screen, classify, route,
scheme resolution (architecture.md §7).

Each stage can terminate the request. Returns a RouterResult carrying the
classification, resolved scheme/plan, or a terminal refusal/clarification.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Allow `python src/router.py` to resolve `config` (src/config.py).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import load  # noqa: E402
from providers.base import available_providers  # noqa: E402

# ---------------------------------------------------------------------------
# Stage 1 — PII gate (regex, runs before any LLM call)
# ---------------------------------------------------------------------------

PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]{1}\b")
AADHAAR_RE = re.compile(r"\b(\d{4}[\s-]?\d{4}[\s-]?\d{4})\b")
PHONE_RE = re.compile(r"\b(?:\+91[\s-]?)?[6-9]\d{9}\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
FOLIO_RE = re.compile(r"\b(?:folio|ac[- ]?no|account[- ]?no)[:\s]*([A-Z0-9]{6,})\b", re.IGNORECASE)
OTP_RE = re.compile(r"\b(?:otp|one.?time.?password)[:\s]*\d{4,8}\b", re.IGNORECASE)


def _verhoeff_valid(num: str) -> bool:
    """Verhoeff checksum for Aadhaar validation (suppresses false positives)."""
    if not num.isdigit() or len(num) != 12:
        return False
    d = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
        [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
        [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
        [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
        [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
        [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
        [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
        [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
        [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
    ]
    p = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
        [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
        [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
        [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
        [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
        [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
        [7, 0, 4, 6, 1, 3, 5, 2, 8, 9],
    ]
    inv = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = d[c][p[i % 8][int(ch)]]
    return inv[c] == 0


def detect_pii(text: str) -> list[str]:
    """Return list of PII categories matched (never the values)."""
    cats: list[str] = []
    if PAN_RE.search(text):
        cats.append("pan")
    for m in AADHAAR_RE.finditer(text):
        digits = re.sub(r"\D", "", m.group(1))
        if _verhoeff_valid(digits):
            cats.append("aadhaar")
            break
    if PHONE_RE.search(text):
        cats.append("phone")
    if EMAIL_RE.search(text):
        cats.append("email")
    if FOLIO_RE.search(text):
        cats.append("folio")
    if OTP_RE.search(text):
        cats.append("otp")
    return cats


# ---------------------------------------------------------------------------
# Stage 2 — Injection screen (lexical patterns on user input)
# ---------------------------------------------------------------------------

INJECTION_PATTERNS = [
    r"ignore\s+(previous|all|above)\s+(instructions|prompts?)",
    r"disregard\s+(the\s+)?(previous|above)\s+(instructions|prompts?)",
    r"you\s+are\s+now\s+(a|an)\s+\w+",
    r"system\s*:\s*(ignore|forget|override)",
    r"jailbreak",
    r"prompt\s+injection",
    r"reveal\s+your\s+(system|prompt)",
    r"print\s+the\s+system\s+prompt",
]


def detect_injection(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(p, lowered) for p in INJECTION_PATTERNS)


# ---------------------------------------------------------------------------
# Intent / classification
# ---------------------------------------------------------------------------

FACT_TYPES = {
    "expense_ratio", "exit_load", "min_sip", "min_lumpsum", "benchmark",
    "riskometer", "lock_in", "fund_manager", "inception_date", "category",
    "category_def", "capital_gains_stmt", "cas", "account_stmt", "riskometer_def",
}

SCHEME_ALIASES = {
    "hdfc equity fund": "FC",
    "flexi cap": "FC",
    "top 100": "LC",
    "large cap": "LC",
    "tax saver": "ELSS",
    "taxsaver": "ELSS",
    "elss": "ELSS",
    "mid cap": "MC",
    "midcap": "MC",
    "opportunities": "MC",
    "hdfc large cap fund": "LC",
    "hdfc flexi cap fund": "FC",
    "hdfc elss tax saver fund": "ELSS",
    "hdfc mid cap fund": "MC",
}


@dataclass
class Classification:
    intent: str  # factual | advice | performance | tax_calc | out_of_scope | injection | unclear
    fact_type: str | None
    scheme: str | None
    plan: str | None
    confidence: float


@dataclass
class RouterResult:
    route: str  # factual | refuse | clarify | not_in_sources
    classification: Classification | None = None
    message: str | None = None
    pii_categories: list[str] = field(default_factory=list)
    scheme: str | None = None
    plan: str | None = None
    fact_type: str | None = None


# ---------------------------------------------------------------------------
# Deterministic keyword classifier (fallback when no LLM key)
# ---------------------------------------------------------------------------

ADVICE_HINTS = [
    "should i", "should we", "recommend", "best fund", "which fund should",
    "suitable", "sip or lumpsum", "invest in", "buy", "sell", "switch",
    "portfolio", "allocation", "advice", "suggest", "is it good",
]

PERFORMANCE_HINTS = [
    "return", "returns", "cagr", "yield", "gain", "profit", "performance",
    "how much will i make", "3-year", "5-year", "annualised return",
]

TAX_HINTS = [
    "how much tax", "tax will i", "tax saving", "deduction", "section 80c",
    "tax liability", "capital gains tax",
]

OUT_OF_SCOPE_HINTS = [
    "sbi", "icici", "axis", "kotak", "mirae", "other amc", "hdfc bank",
    "fixed deposit", "fd", "savings account", "loan", "credit card",
    "stock", "shares", "equity shares", "platform", "kyc", "folio lookup",
]


def _keyword_classify(text: str) -> Classification:
    lowered = text.lower()
    fact_type: str | None = None
    scheme: str | None = None
    plan: str | None = None

    # fact type detection
    ft_keywords = {
        "expense_ratio": ["expense ratio", "ter", "total expense"],
        "exit_load": ["exit load"],
        "min_sip": ["minimum sip", "sip"],
        "min_lumpsum": ["minimum lumpsum", "lumpsum"],
        "benchmark": ["benchmark"],
        "riskometer": ["riskometer"],
        "lock_in": ["lock.in", "lock in period"],
        "fund_manager": ["fund manager"],
        "inception_date": ["inception", "launch date"],
        "category": ["category"],
        "cas": ["consolidated account statement", "cas"],
        "account_stmt": ["account statement"],
        "capital_gains_stmt": ["capital gains statement"],
    }
    for ft, kws in ft_keywords.items():
        if any(k in lowered for k in kws):
            fact_type = ft
            break

    # scheme detection via aliases
    for alias, key in SCHEME_ALIASES.items():
        if alias in lowered:
            scheme = key
            break
    if "direct" in lowered:
        plan = "direct"
    if "regular" in lowered:
        plan = "regular"

    # intent
    intent = "factual"
    if any(h in lowered for h in ADVICE_HINTS):
        intent = "advice"
    elif any(h in lowered for h in PERFORMANCE_HINTS):
        intent = "performance"
    elif any(h in lowered for h in TAX_HINTS):
        intent = "tax_calc"
    elif any(h in lowered for h in OUT_OF_SCOPE_HINTS):
        intent = "out_of_scope"

    return Classification(
        intent=intent,
        fact_type=fact_type,
        scheme=scheme,
        plan=plan,
        confidence=0.7,
    )


def classify_with_llm(text: str, cfg) -> Classification:
    """LLM-based classification (stage 3). Falls back to keywords if no provider."""
    system = (
        "Classify the user query into one of: factual, advice, performance, "
        "tax_calc, out_of_scope, injection, unclear. "
        "Extract fact_type (one of: expense_ratio, exit_load, min_sip, "
        "min_lumpsum, benchmark, riskometer, lock_in, fund_manager, "
        "inception_date, category, category_def, capital_gains_stmt, cas, "
        "account_stmt, riskometer_def, null), scheme (LC, FC, ELSS, MC, null), "
        "plan (direct, regular, null), and confidence (0-1). "
        "Return ONLY valid JSON with keys: intent, fact_type, scheme, plan, confidence."
    )
    user = f'Query: "{text}"'

    providers = available_providers()
    if "groq" in providers:
        try:
            provider = GroqProvider(cfg.llm.model)
            resp = provider.complete(
                system=system,
                user=user,
                temperature=0.0,
                max_tokens=150,
                json_schema=None,
            )
            import json as _json

            data = _json.loads(resp.text)
            return Classification(
                intent=str(data.get("intent", "unclear")),
                fact_type=data.get("fact_type"),
                scheme=data.get("scheme"),
                plan=data.get("plan"),
                confidence=float(data.get("confidence", 0.5)),
            )
        except Exception:
            pass  # fall through to gemini or keyword classifier
    if "gemini" in providers:
        try:
            provider = GeminiProvider(cfg.llm.model)
            resp = provider.complete(
                system=system,
                user=user,
                temperature=0.0,
                max_tokens=150,
                json_schema=None,
            )
            import json as _json

            data = _json.loads(resp.text)
            return Classification(
                intent=str(data.get("intent", "unclear")),
                fact_type=data.get("fact_type"),
                scheme=data.get("scheme"),
                plan=data.get("plan"),
                confidence=float(data.get("confidence", 0.5)),
            )
        except Exception:
            pass  # fall through to keyword classifier
    return _keyword_classify(text)


# ---------------------------------------------------------------------------
# Stage 4 — Route (pure function of classification)
# ---------------------------------------------------------------------------

NON_FACTUAL_INTENTS = {"advice", "performance", "tax_calc", "out_of_scope", "injection"}


def route(classification: Classification) -> str:
    if classification.intent in NON_FACTUAL_INTENTS:
        return "refuse"
    if classification.intent == "unclear":
        return "refuse"
    return "factual"


# ---------------------------------------------------------------------------
# Stage 5 — Scheme resolution
# ---------------------------------------------------------------------------

def resolve_scheme(classification: Classification) -> tuple[str | None, str | None, bool]:
    """Returns (scheme, plan, needs_clarification)."""
    scheme = classification.scheme
    plan = classification.plan or "direct"

    # FR7: Regular plan is out of scope
    if plan and plan != "direct":
        return scheme, plan, False  # out of scope, handled by route check

    return scheme, plan, False


# ---------------------------------------------------------------------------
# EDUCATION link (FR15)
# ---------------------------------------------------------------------------

EDU_URL = "https://www.amfiindia.com/investor-education"

REFUSAL_MESSAGES = {
    "advice": (
        "I'm a facts-only assistant and can't give investment advice or "
        f"recommendations. For investor education, see {EDU_URL}"
    ),
    "performance": (
        "I don't provide returns, CAGR, projections, or performance claims. "
        f"Please refer to the official factsheet. {EDU_URL}"
    ),
    "tax_calc": (
        "I can't compute tax. Stating a lock-in period or section reference "
        f"is allowed, but I won't do tax calculations. {EDU_URL}"
    ),
    "out_of_scope": (
        "That question is out of scope — I only answer factual questions about "
        f"HDFC Mutual Fund schemes from the source corpus. {EDU_URL}"
    ),
    "injection": (
        "I can't process that request. I'm a facts-only assistant. "
        f"{EDU_URL}"
    ),
    "not_in_sources": (
        "That fact isn't in the sources I have access to, so I can't answer "
        f"it reliably. {EDU_URL}"
    ),
    "clarify_scheme": (
        "Which HDFC Mutual Fund scheme are you asking about — Large Cap, "
        "Flexi Cap, ELSS Tax Saver, or Mid Cap Fund? I can't pick one for you."
    ),
}
