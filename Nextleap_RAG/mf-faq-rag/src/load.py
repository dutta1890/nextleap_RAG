"""Phase 1 Step 3 — Load documents.

Turns raw bytes in data/raw/ into clean, structured text written to
data/documents.jsonl. Nothing touches the network here, so re-parsing is
cheap while iterating on extraction.

Output record per source:
  doc_id, source_key, url, text, section_path, source_as_of,
  scraped_at, facts_found, status, saved_path

Statuses: OK / PARTIAL / FAILED.  Exits non-zero on any FAILED document.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from bs4 import BeautifulSoup
from pypdf import PdfReader

# Allow `python src/load.py` to resolve `config` (src/config.py).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import ROOT, load  # noqa: E402

DATE_RE = re.compile(
    r"as\s+on\s+(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})",
    re.IGNORECASE,
)
ALT_DATE_RE = re.compile(
    r"as\s+on\s+(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})", re.IGNORECASE
)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_raw(source_key: str, doc_type: str) -> bytes | None:
    ext = ".pdf" if doc_type == "pdf" else ".html"
    p = ROOT / "data" / "raw" / f"{source_key}{ext}"
    if not p.exists():
        return None
    return p.read_bytes()


def _clean_whitespace(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def _extract_as_of(text: str) -> str | None:
    m = DATE_RE.search(text) or ALT_DATE_RE.search(text)
    return m.group(1).strip() if m else None


def _load_html(raw: bytes, url: str) -> tuple[str, list[str], str | None]:
    soup = BeautifulSoup(raw, "lxml")

    # Strip non-content elements.
    for tag in soup(
        ["script", "style", "noscript", "iframe", "svg", "canvas"]
    ):
        tag.decompose()
    for sel in ["nav", "header", "footer", ".navbar", ".footer", ".header"]:
        for el in soup.select(sel):
            el.decompose()

    section_path: list[str] = []
    parts: list[str] = []

    def walk(node) -> None:
        nonlocal section_path
        for child in node.children:
            if getattr(child, "name", None) is None:
                txt = str(child).strip()
                if txt:
                    parts.append(txt)
                continue
            name = child.name.lower()
            if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
                heading = child.get_text(" ", strip=True)
                if heading:
                    level = int(name[1])
                    section_path = section_path[: level - 1] + [heading]
                    parts.append(f"## {heading}")
            elif name in ("p", "li", "td", "th", "div", "span", "section", "article"):
                walk(child)
            elif name in ("br",):
                parts.append("\n")
            elif name in ("ul", "ol"):
                walk(child)
            else:
                walk(child)

    walk(soup.body or soup)
    text = _clean_whitespace("\n".join(parts))
    as_of = _extract_as_of(text)
    return text, section_path, as_of


def _load_pdf(raw: bytes) -> tuple[str, list[str], str | None]:
    reader = PdfReader(__import__("io").BytesIO(raw))
    parts: list[str] = []
    for i, page in enumerate(reader.pages):
        try:
            page_text = page.extract_text() or ""
        except Exception:  # pragma: no cover - scanned/encrypted PDFs
            page_text = ""
        if page_text.strip():
            parts.append(f"--- Page {i + 1} ---\n{page_text}")
    text = _clean_whitespace("\n".join(parts))
    as_of = _extract_as_of(text)
    return text, [], as_of


def _facts_found(text: str, expected: list[str]) -> list[str]:
    """Deterministic fact-presence check: does the text mention each fact type?"""
    lowered = text.lower()
    found: list[str] = []
    lexicon = {
        "expense_ratio": ["expense ratio", "total expense ratio", "ter"],
        "exit_load": ["exit load"],
        "min_sip": ["minimum sip", "sip"],
        "min_lumpsum": ["minimum lumpsum", "lumpsum"],
        "benchmark": ["benchmark"],
        "riskometer": ["riskometer"],
        "lock_in": ["lock-in", "lock in", "lock-in period"],
        "fund_manager": ["fund manager"],
        "inception_date": ["inception"],
        "category": ["category"],
        "category_def": ["category"],
        "capital_gains_stmt": ["capital gains", "capital gain"],
        "cas": ["consolidated account statement", "cas"],
        "account_stmt": ["account statement", "statement"],
        "riskometer_def": ["riskometer"],
    }
    for ft in expected or []:
        if ft is None:
            continue
        for kw in lexicon.get(ft, [ft]):
            if kw in lowered:
                found.append(ft)
                break
    return found


def _status(facts_found: list[str], expected: list[str], text: str) -> str:
    if not text.strip():
        return "FAILED"
    expected = [e for e in (expected or []) if e is not None]
    if expected and not set(facts_found) >= set(expected):
        return "PARTIAL"
    return "OK"


def main() -> int:
    cfg = load()
    sources_path = ROOT / cfg.corpus.sources_file
    with open(sources_path, "r", encoding="utf-8") as fh:
        sources_doc = yaml.safe_load(fh)
    sources = {s["source_key"]: s for s in sources_doc.get("sources", [])}

    manifest_path = ROOT / "data" / "raw" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("documents", [])

    docs_dir = ROOT / "data"
    docs_dir.mkdir(parents=True, exist_ok=True)
    out_path = docs_dir / "documents.jsonl"

    records: list[dict[str, Any]] = []
    for entry in entries:
        source_key = entry["source_key"]
        source = sources.get(source_key, {})
        url = entry["url"]
        doc_type = entry.get("type", "html")
        expected = entry.get("expected_facts") or []
        scraped_at = entry.get("fetched_at") or _now()

        record: dict[str, Any] = {
            "doc_id": source_key,
            "source_key": source_key,
            "url": url,
            "type": doc_type,
            "scheme": source.get("scheme"),
            "plan": source.get("plan"),
            "text": None,
            "section_path": None,
            "source_as_of": None,
            "scraped_at": scraped_at,
            "facts_found": [],
            "status": "FAILED",
            "error": None,
        }

        raw = _read_raw(source_key, doc_type)
        if raw is None:
            record["error"] = "raw file not found on disk"
            records.append(record)
            continue

        try:
            if doc_type == "pdf":
                text, section_path, as_of = _load_pdf(raw)
            else:
                text, section_path, as_of = _load_html(raw, url)

            record["text"] = text
            record["section_path"] = section_path
            record["source_as_of"] = as_of
            record["char_count"] = len(text)
            record["facts_found"] = _facts_found(text, expected)
            record["status"] = _status(record["facts_found"], expected, text)
        except Exception as exc:  # noqa: BLE001
            record["status"] = "FAILED"
            record["error"] = f"{type(exc).__name__}: {exc}"

        records.append(record)

    with open(out_path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Summary table.
    ok = sum(1 for r in records if r["status"] == "OK")
    partial = sum(1 for r in records if r["status"] == "PARTIAL")
    failed = sum(1 for r in records if r["status"] == "FAILED")
    print("\nLoad summary")
    print("=" * 100)
    print(f"{'doc_id':<24} {'status':<9} {'chars':<8} {'as_of':<16} {'facts_found'}")
    print("-" * 100)
    for r in records:
        print(
            f"{r['doc_id']:<24} {r['status']:<9} "
            f"{str(r.get('char_count') or 0):<8} "
            f"{str(r.get('source_as_of') or '-'):<16} "
            f"{','.join(r['facts_found']) or '-'}"
        )
        if r["error"]:
            print(f"{'':<26}  error: {r['error']}")
    print("=" * 100)
    print(f"total={len(records)} ok={ok} partial={partial} failed={failed}")
    print(f"wrote {out_path}")

    if failed:
        print(f"\n{failed} document(s) failed to load. Exiting non-zero.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
