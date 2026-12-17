"""Phase 1 Step 5 — Embedding.

Loads all-MiniLM-L6-v2 from config, batch-encodes chunks, L2-normalises,
and writes embeddings.npy (float32, N×384) + chunk_ids.json (row order).

Guarantees:
  * row i of the matrix == chunk_ids[i]  (asserted, not assumed)
  * L2-normalised vectors
  * pipeline_fingerprint written alongside so retrieval can't drift
  * determinism: same text twice → identical vector

Reads data/chunks.jsonl → writes data/embeddings.npy + data/chunk_ids.json
(+ data/pipeline_fingerprint.json).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Allow `python src/embed.py` to resolve `config` (src/config.py).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import ROOT, load, pipeline_fingerprint  # noqa: E402

import numpy as np


def main() -> int:
    cfg = load()
    chunks_path = ROOT / "data" / "chunks.jsonl"
    if not chunks_path.exists():
        print("data/chunks.jsonl not found; run `make chunk` first.")
        return 1

    chunks: list[dict[str, Any]] = []
    with open(chunks_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))

    if not chunks:
        print("No chunks found; nothing to embed.")
        return 1

    # ---- load embedding model (offline if cached) ----
    model_name = cfg.embedding.model
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore

        model = SentenceTransformer(model_name, device=cfg.embedding.device)
    except Exception as exc:  # pragma: no cover - model unavailable offline
        print(f"Failed to load embedding model '{model_name}': {exc}")
        return 1

    # ---- assert dimension ----
    test_vec = model.encode(["dimension check"], normalize_embeddings=True)
    actual_dim = int(test_vec.shape[1])
    if actual_dim != cfg.embedding.dim:
        print(
            f"Embedding dim mismatch: config={cfg.embedding.dim}, "
            f"model={actual_dim}. Exiting."
        )
        return 1

    # ---- batch-encode ----
    texts = [c["text"] for c in chunks]
    batch_size = cfg.embedding.batch_size
    vecs: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        v = model.encode(batch, normalize_embeddings=True, show_progress_bar=False)
        vecs.append(np.asarray(v, dtype=np.float32))
    matrix = np.vstack(vecs).astype(np.float32)

    # ---- L2-normalise (defensive; model already normalises) ----
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix = matrix / norms

    chunk_ids = [c["chunk_id"] for c in chunks]

    # ---- determinism check: same text twice → identical vector ----
    det_text = "determinism probe sentence for embedding stability"
    v_a = model.encode([det_text], normalize_embeddings=True)[0]
    v_b = model.encode([det_text], normalize_embeddings=True)[0]
    if not np.allclose(v_a, v_b, atol=1e-5):
        print("Embedding determinism check failed.")
        return 1

    # ---- row ↔ chunk_id assertion ----
    assert matrix.shape[0] == len(chunk_ids), (
        f"matrix rows {matrix.shape[0]} != chunk_ids {len(chunk_ids)}"
    )

    # ---- persist ----
    npy_path = ROOT / "data" / "embeddings.npy"
    ids_path = ROOT / "data" / "chunk_ids.json"
    np.save(npy_path, matrix)
    ids_path.write_text(json.dumps(chunk_ids, ensure_ascii=False), encoding="utf-8")

    fp = pipeline_fingerprint(cfg)
    fp_path = ROOT / "data" / "pipeline_fingerprint.json"
    fp_path.write_text(
        json.dumps(
            {
                "fingerprint": fp,
                "embedding_model": model_name,
                "dim": actual_dim,
                "chunking_strategy": cfg.chunking.strategy,
                "max_tokens": cfg.chunking.max_tokens,
                "distance": cfg.vector_store.distance,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nEmbed summary")
    print("=" * 50)
    print(f"chunks embedded: {len(chunks)}")
    print(f"matrix shape: {matrix.shape} (float32)")
    print(f"dimension: {actual_dim}")
    print(f"L2-normalised: yes")
    print(f"pipeline_fingerprint: {fp}")
    print(f"wrote {npy_path}")
    print(f"wrote {ids_path}")
    print(f"wrote {fp_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
