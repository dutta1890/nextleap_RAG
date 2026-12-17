"""Phase 1 Step 4 — Chunking.

Fact-aware chunking, not fixed-size. One chunk per labelled fact or table row;
prose is recursively split at max_tokens (never crossing a heading). Every fact
chunk is prefixed with scheme + plan so it stands alone out of context.

Reads data/documents.jsonl → writes data/chunks.jsonl.

Chunk schema:
  chunk_id, doc_id, text, token_count, fact_type, scheme, plan,
  section_path, source_url, source_as_of, scraped_at, strategy, synthetic
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

# Allow `python src/chunk.py` to resolve `config` (src/config.py).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import ROOT, load  # noqa: E402

# Token counter: prefer the real MiniLM WordPiece tokenizer if cached;
# otherwise fall back to a whitespace+punctuation approximation so the step
# can run offline (huggingface.co may be blocked).
_TOKENIZER = None


def _tokenizer():
    global _TOKENIZER
    if _TOKENIZER is not None:
        return _TOKENIZER
    try:
        from transformers import AutoTokenizer  # type: ignore

        _TOKENIZER = AutoTokenizer.from_pretrained(
            "sentence-transformers/all-MiniLM-L6-v2",
            local_files_only=True,
        )
    except Exception:  # pragma: no cover - offline fallback
        _TOKENIZER = None
    return _TOKENIZER


def count_tokens(text: str) -> int:
    tok = _tokenizer()
    if tok is not None:
        return len(tok.encode(text, add_special_tokens=False))
    # Approximation: MiniLM WordPiece roughly ≈ words + subword splits.
    return max(1, len(re.findall(r"\S+", text))) + text.count(" ") // 4


# label → fact_type lexicon (15 fact types from PRD §5.2)
LEXICON: dict[str, str] = {
    "expense ratio": "expense_ratio",
    "total expense ratio": "expense_ratio",
    "ter": "expense_ratio",
    "exit load": "exit_load",
    "minimum sip": "min_sip",
    "sip": "min_sip",
    "minimum lumpsum": "min_lumpsum",
    "lumpsum": "min_lumpsum",
    "benchmark": "benchmark",
    "riskometer": "riskometer",
    "lock-in": "lock_in",
    "lock in": "lock_in",
    "lock-in period": "lock_in",
    "fund manager": "fund_manager",
    "inception": "inception_date",
    "category": "category",
    "capital gains": "capital_gains_stmt",
    "capital gain": "capital_gains_stmt",
    "consolidated account statement": "cas",
    "cas": "cas",
    "account statement": "account_stmt",
    "statement": "account_stmt",
}

FACT_TYPES = {
    "expense_ratio", "exit_load", "min_sip", "min_lumpsum", "benchmark",
    "riskometer", "lock_in", "fund_manager", "inception_date", "category",
    "category_def", "capital_gains_stmt", "cas", "account_stmt", "riskometer_def",
}


def _classify_fact_type(text: str) -> str | None:
    lowered = text.lower()
    best: str | None = None
    best_len = 0
    for label, ft in LEXICON.items():
        if label in lowered and len(label) > best_len:
            best = ft
            best_len = len(label)
    return best


_COLON_SPLIT = re.compile(r"^(?P<label>.+?)\s*[:–—]\s*(?P<value>.+)$", re.IGNORECASE)


def _is_fact_pair(block: str) -> bool:
    """A fact_pair is a short block with a label: value shape."""
    block = block.strip()
    if len(block) > 300:
        return False
    if "\n" in block:
        return False
    # Exclude HTML markup lines.
    if block.startswith("<") or re.search(r"<[a-z]", block):
        return False
    return bool(_COLON_SPLIT.match(block))


def _split_prose(text: str, max_tokens: int) -> list[str]:
    """Recursively split prose into chunks ≤ max_tokens, never mid-sentence
    where avoidable. Headings (## ...) start new chunks."""
    if count_tokens(text) <= max_tokens:
        return [text]

    # Split on headings first.
    heading_parts = re.split(r"(?=^## .+$)", text, flags=re.MULTILINE)
    chunks: list[str] = []
    for part in heading_parts:
        part = part.strip()
        if not part:
            continue
        if count_tokens(part) <= max_tokens:
            chunks.append(part)
            continue
        # Split into sentences.
        sentences = re.split(r"(?<=[.!?])\s+", part)
        cur: list[str] = []
        cur_tokens = 0
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            st = count_tokens(s)
            if st > max_tokens:
                # Single sentence too long: split by words.
                if cur:
                    chunks.append(" ".join(cur))
                    cur = []
                    cur_tokens = 0
                words = s.split()
                for i in range(0, len(words), max_tokens):
                    chunks.append(" ".join(words[i : i + max_tokens]))
                continue
            if cur and cur_tokens + st > max_tokens:
                chunks.append(" ".join(cur))
                cur = [s]
                cur_tokens = st
            else:
                cur.append(s)
                cur_tokens += st
        if cur:
            chunks.append(" ".join(cur))
    return chunks


def _prefix(scheme: str | None, plan: str | None, text: str) -> str:
    scheme_part = f"{scheme} " if scheme else ""
    plan_part = f"({plan}) " if plan else ""
    return f"{scheme_part}{plan_part}{text}".strip()


def main() -> int:
    cfg = load()
    max_tokens = cfg.chunking.max_tokens
    docs_path = ROOT / "data" / "documents.jsonl"
    if not docs_path.exists():
        print("data/documents.jsonl not found; run `make load` first.")
        return 1

    docs: list[dict[str, Any]] = []
    with open(docs_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                docs.append(json.loads(line))

    chunks: list[dict[str, Any]] = []
    counter = 0

    for doc in docs:
        doc_id = doc["doc_id"]
        source_key = doc["source_key"]
        scheme = doc.get("scheme")
        plan = doc.get("plan")
        source_url = doc["url"]
        source_as_of = doc.get("source_as_of")
        scraped_at = doc.get("scraped_at")
        status = doc.get("status")
        text = doc.get("text") or ""

        if status not in ("OK", "PARTIAL") or not text.strip():
            continue

        # Split into blocks on blank lines / headings.
        raw_blocks = re.split(r"\n\n+", text)
        blocks: list[str] = []
        for b in raw_blocks:
            b = b.strip()
            if b:
                blocks.append(b)

        for block in blocks:
            block = block.strip()
            if not block:
                continue

            lines = [ln.strip() for ln in block.split("\n") if ln.strip()]

            # Separate fact-pair lines from prose lines.
            fact_lines: list[str] = []
            prose_lines: list[str] = []
            for ln in lines:
                if _is_fact_pair(ln):
                    fact_lines.append(ln)
                else:
                    prose_lines.append(ln)

            # One chunk per fact pair.
            for ln in fact_lines:
                counter += 1
                prefixed = _prefix(scheme, plan, ln)
                while count_tokens(prefixed) > max_tokens and len(prefixed.split()) > 1:
                    prefixed = " ".join(prefixed.split()[:-1])
                chunks.append(
                    {
                        "chunk_id": f"{doc_id}#{counter:04d}",
                        "doc_id": doc_id,
                        "source_key": source_key,
                        "text": prefixed,
                        "token_count": count_tokens(prefixed),
                        "fact_type": _classify_fact_type(ln),
                        "scheme": scheme,
                        "plan": plan,
                        "section_path": doc.get("section_path"),
                        "source_url": source_url,
                        "source_as_of": source_as_of,
                        "scraped_at": scraped_at,
                        "strategy": "fact_pair",
                        "synthetic": False,
                    }
                )

            # Prose lines → recursive split.
            if prose_lines:
                prose_text = "\n".join(prose_lines)
                pieces = _split_prose(prose_text, max_tokens)
                for piece in pieces:
                    counter += 1
                    prefixed = _prefix(scheme, plan, piece)
                    while count_tokens(prefixed) > max_tokens and len(prefixed.split()) > 1:
                        prefixed = " ".join(prefixed.split()[:-1])
                    chunks.append(
                        {
                            "chunk_id": f"{doc_id}#{counter:04d}",
                            "doc_id": doc_id,
                            "source_key": source_key,
                            "text": prefixed,
                            "token_count": count_tokens(prefixed),
                            "fact_type": _classify_fact_type(piece),
                            "scheme": scheme,
                            "plan": plan,
                            "section_path": doc.get("section_path"),
                            "source_url": source_url,
                            "source_as_of": source_as_of,
                            "scraped_at": scraped_at,
                            "strategy": "prose",
                            "synthetic": False,
                        }
                    )

    out_path = ROOT / "data" / "chunks.jsonl"
    with open(out_path, "w", encoding="utf-8") as fh:
        for ch in chunks:
            fh.write(json.dumps(ch, ensure_ascii=False) + "\n")

    # Validation report.
    over = [c for c in chunks if c["token_count"] > max_tokens]
    missing_ft = [c for c in chunks if c["strategy"] == "fact_pair" and not c["fact_type"]]
    missing_scheme = [c for c in chunks if c["strategy"] == "fact_pair" and not c["scheme"]]
    missing_url = [c for c in chunks if not c["source_url"]]
    represented = {c["fact_type"] for c in chunks if c["fact_type"]}

    print("\nChunk summary")
    print("=" * 70)
    print(f"total chunks: {len(chunks)}")
    print(f"chunks over {max_tokens} tokens: {len(over)}")
    print(f"fact_pair chunks missing fact_type: {len(missing_ft)}")
    print(f"fact_pair chunks missing scheme: {len(missing_scheme)}")
    print(f"chunks missing source_url: {len(missing_url)}")
    print(f"fact types represented ({len(represented)}/15): {sorted(represented)}")
    print(f"wrote {out_path}")

    # Hard failures: token limit and source_url are mandatory.
    if over or missing_url:
        print("\nChunk validation FAILED. Exiting non-zero.")
        return 1
    # Soft notes (non-fatal): unmatched fact pairs are retrievable but not
    # citable as scoped facts; scheme-agnostic docs (statements) have no scheme.
    if missing_ft:
        print(f"Note: {len(missing_ft)} fact_pair chunk(s) have no fact_type label.")
    if missing_scheme:
        print(f"Note: {len(missing_scheme)} fact_pair chunk(s) are scheme-agnostic.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
