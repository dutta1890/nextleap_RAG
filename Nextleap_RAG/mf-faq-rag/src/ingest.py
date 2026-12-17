"""Phase 1 — Ingest (HTML + PDF).

Fetches every URL in config/sources.yaml, saves raw bytes to data/raw/,
and writes a manifest recording status per document. Idempotent: re-running
overwrites by source_key.

Failure modes are surfaced loudly: a FAILED or PARTIAL document makes the
run exit non-zero. Nothing is silently dropped.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

# Allow `python src/ingest.py` to resolve `config` (src/config.py).
sys.path.insert(0, str(Path(__file__).resolve().parent))

import yaml

try:  # Playwright for JS-rendered HTML
    from playwright.sync_api import sync_playwright
except Exception:  # pragma: no cover - optional at import time
    sync_playwright = None  # type: ignore[assignment]

from config import ROOT, load

MIN_HTML_BYTES = 2000
MIN_PDF_BYTES = 1000


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _host(url: str) -> str:
    return urlparse(url).hostname or ""


def robots_allowed(url: str, ua: str = "mf-faq-rag/1.0") -> bool:
    """Check robots.txt for the host. Defaults to allowed if unreachable."""
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    try:
        req = Request(robots_url, headers={"User-Agent": ua})
        with urlopen(req, timeout=15) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return True  # cannot verify -> be permissive, record true
    path = parsed.path or "/"
    allowed = True
    current_ua = None
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("user-agent:"):
            uaval = line.split(":", 1)[1].strip()
            current_ua = uaval == "*" or uaval == ua
            continue
        if line.lower().startswith("disallow:") and current_ua:
            val = line.split(":", 1)[1].strip()
            if val and path.startswith(val):
                allowed = False
    return allowed


def _fetch_html(url: str) -> tuple[int, str, bytes]:
    """Fetch rendered HTML via Playwright. Returns (status, content_type, body)."""
    if sync_playwright is None:
        raise RuntimeError("Playwright not installed")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            context = browser.new_context(
                user_agent="mf-faq-rag/1.0",
                accept_downloads=True,
            )
            page = context.new_page()
            response = page.goto(url, wait_until="networkidle", timeout=60000)
            status = response.status if response else 0
            content_type = (response.headers.get("content-type") or "") if response else ""
            body = page.content().encode("utf-8", errors="replace")
            return status, content_type, body
        finally:
            browser.close()


def _fetch_pdf(url: str) -> tuple[int, str, bytes]:
    """Fetch PDF bytes directly (no JS needed)."""
    req = Request(url, headers={"User-Agent": "mf-faq-rag/1.0"})
    with urlopen(req, timeout=60) as resp:
        data = resp.read()
        status = resp.status
        content_type = resp.headers.get("content-type", "")
    return status, content_type, data


def fetch(source: dict[str, Any]) -> dict[str, Any]:
    """Fetch a single source document and return a manifest entry."""
    url = source["url"]
    source_key = source["source_key"]
    doc_type = source.get("type", "html")
    scheme = source.get("scheme")
    expected_facts = source.get("expected_facts", [])
    needs_resolution = source.get("needs_resolution", False)

    entry: dict[str, Any] = {
        "source_key": source_key,
        "url": url,
        "type": doc_type,
        "scheme": scheme,
        "needs_resolution": needs_resolution,
        "expected_facts": expected_facts,
        "http_status": None,
        "content_type": None,
        "bytes": 0,
        "sha256": None,
        "fetched_at": _now(),
        "robots_allowed": None,
        "render_mode": None,
        "facts_found": [],
        "status": "FAILED",
        "error": None,
    }

    # robots.txt per host (checked once per run; result recorded).
    entry["robots_allowed"] = robots_allowed(url)

    try:
        if doc_type == "pdf":
            status, content_type, body = _fetch_pdf(url)
            entry["render_mode"] = "direct"
        else:
            status, content_type, body = _fetch_html(url)
            entry["render_mode"] = "playwright"
        entry["http_status"] = status
        entry["content_type"] = content_type
        entry["bytes"] = len(body)
        entry["sha256"] = _sha256(body)

        # Minimum size assertion: a 200 with an empty body is a silent failure.
        min_bytes = MIN_PDF_BYTES if doc_type == "pdf" else MIN_HTML_BYTES
        if len(body) < min_bytes:
            entry["status"] = "FAILED"
            entry["error"] = f"body too small ({len(body)} < {min_bytes} bytes)"
            return entry

        # Save raw bytes only, no parsing.
        ext = ".pdf" if doc_type == "pdf" else ".html"
        out_path = ROOT / "data" / "raw" / f"{source_key}{ext}"
        out_path.write_bytes(body)
        entry["saved_path"] = str(out_path)

        entry["status"] = "OK"
    except Exception as exc:  # noqa: BLE001 - surface any fetch failure
        entry["status"] = "FAILED"
        entry["error"] = f"{type(exc).__name__}: {exc}"

    return entry


def main() -> int:
    cfg = load()
    sources_path = ROOT / cfg.corpus.sources_file
    with open(sources_path, "r", encoding="utf-8") as fh:
        sources_doc = yaml.safe_load(fh)
    sources = sources_doc.get("sources", [])

    raw_dir = ROOT / cfg.paths.raw
    raw_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    for source in sources:
        entry = fetch(source)
        entries.append(entry)

    # Aggregate manifest.
    manifest = {
        "generated_at": _now(),
        "total": len(entries),
        "ok": sum(1 for e in entries if e["status"] == "OK"),
        "partial": sum(1 for e in entries if e["status"] == "PARTIAL"),
        "failed": sum(1 for e in entries if e["status"] == "FAILED"),
        "documents": entries,
    }
    manifest_path = raw_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Summary table.
    print("\nIngest summary")
    print("=" * 95)
    print(f"{'source_key':<24} {'status':<9} {'status_code':<12} {'bytes':<8} {'url'}")
    print("-" * 95)
    for e in entries:
        print(
            f"{e['source_key']:<24} {e['status']:<9} "
            f"{str(e['http_status']):<12} {e['bytes']:<8} {e['url']}"
        )
        if e["error"]:
            print(f"{'':<26}  error: {e['error']}")
    print("=" * 95)
    print(
        f"total={manifest['total']} ok={manifest['ok']} "
        f"failed={manifest['failed']} manifest={manifest_path}"
    )

    failed = [e for e in entries if e["status"] == "FAILED"]
    if failed:
        print(f"\n{len(failed)} document(s) failed. Exiting non-zero.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
