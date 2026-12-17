"""Configuration loader for the MF FAQ RAG pipeline.

Reads a single config.yaml (the source of tunables) and interpolates
${VAR} placeholders from .env / environment. Secrets never live in config.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

try:  # optional, for local dev
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - dotenv may be absent
    load_dotenv = None  # type: ignore[assignment]


ROOT = Path(__file__).resolve().parents[1]


def _interpolate(value: Any) -> Any:
    """Recursively replace ${VAR} with environment values."""
    if isinstance(value, str):
        import re

        def repl(m: "re.Match[str]") -> str:
            var = m.group(1)
            return os.environ.get(var, m.group(0))

        return re.sub(r"\$\{([A-Z_][A-Z0-9_]*)\}", repl, value)
    if isinstance(value, dict):
        return {k: _interpolate(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v) for v in value]
    return value


def load_env(env_file: str | Path | None = None) -> None:
    """Load .env into os.environ without overriding existing vars."""
    if load_dotenv is None:
        return
    if env_file is None:
        env_file = ROOT / ".env"
    load_dotenv(dotenv_path=env_file, override=False)


@dataclass
class CorpusConfig:
    sources_file: str
    snapshot_dir: str


@dataclass
class ChunkingConfig:
    strategy: str
    max_tokens: int
    overlap_tokens: int
    prose_min_tokens: int
    synthesise_negative_facts: bool


@dataclass
class EmbeddingConfig:
    model: str
    dim: int
    device: str
    normalize: bool
    batch_size: int


@dataclass
class VectorStoreConfig:
    type: str
    path: str
    collection: str
    distance: str


@dataclass
class RetrievalConfig:
    top_k: int
    similarity_threshold: float
    metadata_filter: bool
    rerank: bool


@dataclass
class LLMConfig:
    provider: str
    model: str
    temperature: float
    max_tokens: int
    fuse_classify_and_answer: bool


@dataclass
class AnswerConfig:
    max_sentences: int
    citations: int
    show_as_of: bool
    refusal_edu_url: str


@dataclass
class PathsConfig:
    raw: str
    documents: str
    chunks: str
    embeddings: str
    traces: str


@dataclass
class AppConfig:
    corpus: CorpusConfig
    chunking: ChunkingConfig
    embedding: EmbeddingConfig
    vector_store: VectorStoreConfig
    retrieval: RetrievalConfig
    llm: LLMConfig
    answer: AnswerConfig
    paths: PathsConfig
    raw_dict: dict = field(repr=False)


def _section(name: str, data: dict) -> Any:
    return data[name]


def load(config_file: str | Path | None = None, env_file: str | Path | None = None) -> AppConfig:
    """Load and interpolate config.yaml into typed dataclasses."""
    load_env(env_file)
    if config_file is None:
        config_file = ROOT / "config" / "config.yaml"
    with open(config_file, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    raw = _interpolate(raw)

    return AppConfig(
        corpus=CorpusConfig(**raw["corpus"]),
        chunking=ChunkingConfig(**raw["chunking"]),
        embedding=EmbeddingConfig(**raw["embedding"]),
        vector_store=VectorStoreConfig(**raw["vector_store"]),
        retrieval=RetrievalConfig(**raw["retrieval"]),
        llm=LLMConfig(**raw["llm"]),
        answer=AnswerConfig(**raw["answer"]),
        paths=PathsConfig(**raw["paths"]),
        raw_dict=raw,
    )


def pipeline_fingerprint(cfg: AppConfig) -> str:
    """Stable fingerprint of the embedding+chunking settings.

    Changing any of these invalidates the index; retrieval must refuse to
    run against a mismatched fingerprint.
    """
    import hashlib

    payload = "|".join(
        [
            cfg.embedding.model,
            str(cfg.embedding.dim),
            cfg.chunking.strategy,
            str(cfg.chunking.max_tokens),
            cfg.vector_store.distance,
        ]
    )
    return "fp_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
