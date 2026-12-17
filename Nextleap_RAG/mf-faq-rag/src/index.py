"""Phase 1 Step 6 — Store in vector DB.

Writes vectors + documents + full metadata to ChromaDB (persistent,
cosine distance). Stamps `pipeline_fingerprint` into collection metadata
so retrieval can't silently run against a mismatched embedding model.

Reads data/embeddings.npy + data/chunk_ids.json + data/chunks.jsonl
→ writes data/chroma/.

Includes a thin store interface (`upsert`, `query`, `count`, `fingerprint`)
so Chroma is swappable for FAISS/Qdrant later.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Protocol

# Allow `python src/index.py` to resolve `config` (src/config.py).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import ROOT, load, pipeline_fingerprint  # noqa: E402

import numpy as np


class VectorStore(Protocol):
    """Thin store interface — Chroma is one implementation."""

    def upsert(self, ids: list[str], vectors: list[list[float]],
               documents: list[str], metadatas: list[dict[str, Any]]) -> None: ...
    def query(self, vector: list[float], top_k: int,
              filter: dict[str, Any] | None = None) -> dict[str, Any]: ...
    def count(self) -> int: ...
    def fingerprint(self) -> str | None: ...


class ChromaStore(VectorStore):
    """ChromaDB persistent client, cosine distance."""

    def __init__(self, path: str, collection: str) -> None:
        import chromadb  # type: ignore

        self._client = chromadb.PersistentClient(path=path)
        self._collection = self._client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"},
        )
        self._path = path
        self._collection_name = collection

    def upsert(self, ids, vectors, documents, metadatas) -> None:
        self._collection.upsert(
            ids=ids,
            embeddings=vectors,
            documents=documents,
            metadatas=metadatas,
        )

    def query(self, vector, top_k, filter=None) -> dict[str, Any]:
        return self._collection.query(
            query_embeddings=[vector],
            n_results=top_k,
            where=filter,
            include=["documents", "metadatas", "distances"],
        )

    def count(self) -> int:
        return int(self._collection.count())

    def fingerprint(self) -> str | None:
        meta = self._collection.metadata or {}
        return meta.get("pipeline_fingerprint")

    def set_fingerprint(self, fp: str) -> None:
        self._collection.modify(metadata={"pipeline_fingerprint": fp})


def main() -> int:
    cfg = load()
    npy_path = ROOT / "data" / "embeddings.npy"
    ids_path = ROOT / "data" / "chunk_ids.json"
    chunks_path = ROOT / "data" / "chunks.jsonl"
    fp_path = ROOT / "data" / "pipeline_fingerprint.json"

    for p in (npy_path, ids_path, chunks_path, fp_path):
        if not p.exists():
            print(f"{p} not found; run previous steps first.")
            return 1

    matrix = np.load(npy_path)
    chunk_ids = json.loads(ids_path.read_text(encoding="utf-8"))

    chunks: dict[str, dict[str, Any]] = {}
    with open(chunks_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                chunks[rec["chunk_id"]] = rec

    if len(chunk_ids) != matrix.shape[0]:
        print(f"chunk_ids ({len(chunk_ids)}) != matrix rows ({matrix.shape[0]})")
        return 1
    assert matrix.shape[1] == cfg.embedding.dim

    store = ChromaStore(path=cfg.vector_store.path,
                        collection=cfg.vector_store.collection)

    fp = pipeline_fingerprint(cfg)
    existing = store.fingerprint()
    if existing and existing != fp:
        print(f"Fingerprint mismatch: collection={existing}, config={fp}")
        print("Re-run embed + index with a consistent embedding model.")
        return 1

    pos = {cid: i for i, cid in enumerate(chunk_ids)}

    ids: list[str] = []
    vectors: list[list[float]] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []

    for cid in chunk_ids:
        rec = chunks.get(cid)
        if rec is None:
            print(f"Missing chunk record for {cid}")
            return 1
        idx = pos[cid]
        ids.append(cid)
        vectors.append(matrix[idx].tolist())
        documents.append(rec["text"])
        metadatas.append({
            "chunk_id": cid,
            "doc_id": rec["doc_id"],
            "source_key": rec.get("source_key"),
            "scheme": rec.get("scheme"),
            "plan": rec.get("plan"),
            "fact_type": rec.get("fact_type"),
            "source_url": rec.get("source_url"),
            "source_as_of": rec.get("source_as_of"),
            "scraped_at": rec.get("scraped_at"),
            "strategy": rec.get("strategy"),
            "synthetic": rec.get("synthetic"),
        })

    store.upsert(ids, vectors, documents, metadatas)
    store.set_fingerprint(fp)

    # Post-write assertion: collection.count() == len(chunks)
    count = store.count()
    if count != len(chunk_ids):
        print(f"Index count mismatch: collection={count}, chunks={len(chunk_ids)}")
        return 1

    # Round-trip test: query a known chunk's text, expect it at rank 1.
    probe_text = chunk_ids and chunks[chunk_ids[0]]["text"]
    probe_vec = matrix[0].tolist()
    res = store.query(probe_vec, top_k=3)
    top_id = res["ids"][0][0]
    if top_id != chunk_ids[0]:
        print(f"Round-trip failed: expected {chunk_ids[0]} at rank 1, got {top_id}")
        return 1

    print("\nIndex summary")
    print("=" * 50)
    print(f"collection: {cfg.vector_store.collection}")
    print(f"path: {cfg.vector_store.path}")
    print(f"distance: {cfg.vector_store.distance}")
    print(f"vectors indexed: {count}")
    print(f"pipeline_fingerprint: {fp}")
    print(f"round-trip rank-1: {top_id} OK")
    print(f"wrote {cfg.vector_store.path}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
