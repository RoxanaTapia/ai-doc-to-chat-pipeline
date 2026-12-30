"""Retrieval knobs from configs/config.yaml.

Story: the demo and retrieve share one frozen set of search defaults.
Steps: read the YAML once, fill missing keys with today's defaults.
Downstream: retrieve, rerank, and keep top k read RetrievalConfig.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from ai_doc.rag.yaml_config import load_yaml_config


@dataclass(frozen=True)
class RetrievalConfig:
    """Frozen knobs for first-stage retrieval and finalize."""

    top_k: int
    fetch_k: int
    early_page_max: int
    bm25_fetch_k: int
    rrf_k: int
    dense_weight: float
    bm25_weight: float
    reranker_top_n: int
    section_aware_enabled: bool
    section_aware_boost: float
    section_aware_min_chunks: int
    max_chunks_per_page: int
    dedupe_similar_chunks: bool
    dedupe_prefix_chars: int


@dataclass(frozen=True)
class RetrievalSettings:
    """Retrieval knobs from configs/config.yaml, with today's defaults."""

    config: RetrievalConfig
    strategy: str
    reranker_enabled: bool
    reranker_model_name: str
    hard_context_filter: bool
    context_min_chunks: int
    context_sufficiency_guard: bool


@lru_cache(maxsize=1)
def load_retrieval_settings() -> RetrievalSettings:
    """Load retrieval settings once so the demo uses one set of defaults.

    Why: the demo used to parse the same YAML block by hand. One reader keeps
    the frozen RetrievalConfig and the hard-filter knobs in sync.
    """
    raw = load_yaml_config()
    rag = raw.get("rag", {}) or {}
    retrieval = rag.get("retrieval", {}) or {}
    reranker = retrieval.get("reranker", {}) or {}
    section = retrieval.get("section_aware", {}) or {}

    top_k = int(rag.get("top_k", 4))
    fetch_k = int(rag.get("fetch_k", 50))
    config = RetrievalConfig(
        top_k=top_k,
        fetch_k=fetch_k,
        early_page_max=int(rag.get("early_page_max", 20)),
        bm25_fetch_k=int(retrieval.get("bm25_fetch_k", fetch_k)),
        rrf_k=int(retrieval.get("rrf_k", 60)),
        dense_weight=float(retrieval.get("dense_weight", 1.0)),
        bm25_weight=float(retrieval.get("bm25_weight", 1.0)),
        reranker_top_n=int(reranker.get("top_n", 50)),
        section_aware_enabled=bool(section.get("enabled", True)),
        section_aware_boost=float(section.get("boost", 1.5)),
        section_aware_min_chunks=int(section.get("min_chunks", 2)),
        max_chunks_per_page=int(retrieval.get("max_chunks_per_page", 2)),
        dedupe_similar_chunks=bool(retrieval.get("dedupe_similar_chunks", True)),
        dedupe_prefix_chars=int(retrieval.get("dedupe_prefix_chars", 180)),
    )
    return RetrievalSettings(
        config=config,
        strategy=str(retrieval.get("strategy", "semantic")).strip().lower(),
        reranker_enabled=bool(reranker.get("enabled", False)),
        reranker_model_name=str(reranker.get("model_name", "BAAI/bge-reranker-base")),
        hard_context_filter=bool(section.get("hard_context_filter", True)),
        context_min_chunks=int(section.get("context_min_chunks", 2)),
        context_sufficiency_guard=bool(retrieval.get("context_sufficiency_guard", True)),
    )
