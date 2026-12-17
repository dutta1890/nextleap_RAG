"""Phase 5a — Retrieve (architecture.md §7.4).

Embed the query with the identical model+normalisation as ingestion,
query Chroma with metadata filter on scheme+fact_type, threshold gate.
If best score < similarity_threshold → not-in-sources, no LLM call.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import load, pipeline_fingerprint  # noqa: E402

import chromadb  # type: ignore
from sentence_transformers import SentenceTransformer  # type: ignore

from providers.base import available_providers
from providers.groq import GroqProvider


def _embed_query(text: str, cfg) -> list[float]:
    model = SentenceTransformer(cfg.embedding.model, device=cfg.embedding.device)
    vec = model.encode([text], normalize_embeddings=True, show_progress_bar=False)
    return vec[0].astype("float32").tolist()


def retrieve(query: str, top_k: int | None = None, threshold: float | None = None,
             scheme: str | None = None, fact_type: str | None = None):
    """Retrieve top-k chunks for a query.

    Returns dict with candidates, best_score, threshold, not_in_sources flag.
    """
    cfg = load()
    if top_k is None:
        top_k = cfg.retrieval.top_k
    if threshold is None:
        threshold = cfg.retrieval.similarity_threshold

    # Fingerprint guard — refuse to run against mismatched embedding model.
    fp_path = Path("data") / "pipeline_fingerprint.json"
    if fp_path.exists():
        stored = json.loads(fp_path.read_text()).get("fingerprint")
        current = pipeline_fingerprint(cfg)
        if stored and stored != current:
            return {
                "error": "fingerprint_mismatch",
                "stored": stored,
                "current": current,
                "candidates": [],
                "not_in_sources": True,
            }

    client = chromadb.PersistentClient(path=cfg.vector_store.path)
    collection = client.get_collection(cfg.vector_store.collection)

    # Metadata filter on scheme + fact_type (prevents wrong fund's number).
    where: dict[str, Any] = {}
    if cfg.retrieval.metadata_filter:
        conditions = []
        if scheme:
            conditions.append({"scheme": scheme})
        if fact_type:
            conditions.append({"fact_type": fact_type})
        if len(conditions) == 1:
            where = conditions[0]
        elif len(conditions) > 1:
            where = {"$and": conditions}

    query_vec = _embed_query(query, cfg)

    kwargs: dict[str, Any] = {
        "query_embeddings": [query_vec],
        "n_results": top_k,
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        kwargs["where"] = where

    res = collection.query(**kwargs)

    candidates = []
    ids = res.get("ids", [[]])[0]
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    # Chroma cosine distance: 0 = identical, 2 = opposite. Similarity = 1 - dist/2.
    for cid, doc, meta, dist in zip(ids, docs, metas, dists):
        similarity = 1.0 - (float(dist) / 2.0)
        candidates.append({
            "chunk_id": cid,
            "text": doc,
            "score": similarity,
            "source_url": meta.get("source_url"),
            "source_as_of": meta.get("source_as_of"),
            "scheme": meta.get("scheme"),
            "fact_type": meta.get("fact_type"),
            "synthetic": meta.get("synthetic"),
            "used": False,
        })

    candidates.sort(key=lambda c: c["score"], reverse=True)
    best_score = candidates[0]["score"] if candidates else 0.0
    not_in_sources = best_score < threshold

    return {
        "candidates": candidates,
        "best_score": best_score,
        "threshold": threshold,
        "top_k": top_k,
        "not_in_sources": not_in_sources,
        "query_vec_dim": cfg.embedding.dim,
    }
