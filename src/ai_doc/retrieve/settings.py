"""Retrieve settings, grouped by the step that reads them.

Story: find, rank, and narrow each take one frozen group, so a reader can map
every knob to one file.
Steps: read the current YAML shape, fill missing keys with today's defaults,
then pack find, rank, and narrow.
Downstream: retrieve hands each step its group. The next card changes the YAML.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from ai_doc.yaml_config import load_yaml_config


@dataclass(frozen=True)
class FindSettings:
    """Knobs find_candidates reads for meaning search, word search, and fusion."""

    strategy: str
    fetch_k: int
    bm25_fetch_k: int
    early_page_max: int
    rrf_k: int
    dense_weight: float
    bm25_weight: float


@dataclass(frozen=True)
class DedupeSettings:
    """Near-duplicate drop that rank applies after the page cap."""

    enabled: bool
    prefix_chars: int


@dataclass(frozen=True)
class SectionBoostSettings:
    """Section-aware boost that rank applies before the page cap."""

    enabled: bool
    boost: float
    min_chunks: int


@dataclass(frozen=True)
class RerankerSettings:
    """Cross-encoder knobs rank and retrieve read when rerank is on."""

    enabled: bool
    model_name: str
    top_n: int


@dataclass(frozen=True)
class RankSettings:
    """Knobs rank reads to rerank, trim, cap, and dedupe."""

    top_k: int
    max_chunks_per_page: int
    dedupe: DedupeSettings
    section_boost: SectionBoostSettings
    reranker: RerankerSettings


@dataclass(frozen=True)
class NarrowSettings:
    """Knobs narrow_to_section reads for the hard section filter."""

    hard_filter: bool
    min_chunks: int


@dataclass(frozen=True)
class RetrieveSettings:
    """Find, rank, and narrow groups for one retrieve call."""

    find: FindSettings
    rank: RankSettings
    narrow: NarrowSettings


@lru_cache(maxsize=1)
def load_retrieve_settings() -> RetrieveSettings:
    """Load retrieve settings once so the demo uses one set of defaults.

    Why: the demo used to parse the same YAML block by hand. One reader keeps
    the find, rank, and narrow groups in sync with configs/config.yaml.
    """
    raw = load_yaml_config()
    rag = raw.get("rag", {}) or {}
    retrieval = rag.get("retrieval", {}) or {}
    reranker = retrieval.get("reranker", {}) or {}
    section = retrieval.get("section_aware", {}) or {}

    top_k = int(rag.get("top_k", 4))
    fetch_k = int(rag.get("fetch_k", 50))
    return RetrieveSettings(
        find=FindSettings(
            strategy=str(retrieval.get("strategy", "semantic")).strip().lower(),
            fetch_k=fetch_k,
            bm25_fetch_k=int(retrieval.get("bm25_fetch_k", fetch_k)),
            early_page_max=int(rag.get("early_page_max", 20)),
            rrf_k=int(retrieval.get("rrf_k", 60)),
            dense_weight=float(retrieval.get("dense_weight", 1.0)),
            bm25_weight=float(retrieval.get("bm25_weight", 1.0)),
        ),
        rank=RankSettings(
            top_k=top_k,
            max_chunks_per_page=int(retrieval.get("max_chunks_per_page", 2)),
            dedupe=DedupeSettings(
                enabled=bool(retrieval.get("dedupe_similar_chunks", True)),
                prefix_chars=int(retrieval.get("dedupe_prefix_chars", 180)),
            ),
            section_boost=SectionBoostSettings(
                enabled=bool(section.get("enabled", True)),
                boost=float(section.get("boost", 1.5)),
                min_chunks=int(section.get("min_chunks", 2)),
            ),
            reranker=RerankerSettings(
                enabled=bool(reranker.get("enabled", False)),
                model_name=str(reranker.get("model_name", "BAAI/bge-reranker-base")),
                top_n=int(reranker.get("top_n", 50)),
            ),
        ),
        narrow=NarrowSettings(
            hard_filter=bool(section.get("hard_context_filter", True)),
            min_chunks=int(section.get("context_min_chunks", 2)),
        ),
    )
