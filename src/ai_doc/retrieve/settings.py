"""Retrieve settings, grouped by the step that reads them.

Story: find, rank, and narrow each take one frozen group, so a reader can map
every knob to one file.
Steps: read the find, rank, and narrow YAML sections, fill missing keys with
today's defaults, then pack find, rank, and narrow.
Downstream: retrieve hands each step its group.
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
    return RetrieveSettings(
        find=_find_settings(_section(raw, "find")),
        rank=_rank_settings(_section(raw, "rank")),
        narrow=_narrow_settings(_section(raw, "narrow")),
    )


def _section(raw: dict, name: str) -> dict:
    """One YAML mapping, or an empty mapping when the key is missing."""
    return raw.get(name, {}) or {}


def _find_settings(find: dict) -> FindSettings:
    """Find knobs, with the same defaults as before the YAML regroup."""
    fetch_k = int(find.get("fetch_k", 50))
    return FindSettings(
        strategy=str(find.get("strategy", "semantic")).strip().lower(),
        fetch_k=fetch_k,
        bm25_fetch_k=int(find.get("bm25_fetch_k", fetch_k)),
        early_page_max=int(find.get("early_page_max", 20)),
        rrf_k=int(find.get("rrf_k", 60)),
        dense_weight=float(find.get("dense_weight", 1.0)),
        bm25_weight=float(find.get("bm25_weight", 1.0)),
    )


def _rank_settings(rank: dict) -> RankSettings:
    """Rank knobs, including the nested dedupe, section boost, and reranker."""
    dedupe = _section(rank, "dedupe")
    section_boost = _section(rank, "section_boost")
    reranker = _section(rank, "reranker")
    return RankSettings(
        top_k=int(rank.get("top_k", 4)),
        max_chunks_per_page=int(rank.get("max_chunks_per_page", 2)),
        dedupe=DedupeSettings(
            enabled=bool(dedupe.get("enabled", True)),
            prefix_chars=int(dedupe.get("prefix_chars", 180)),
        ),
        section_boost=SectionBoostSettings(
            enabled=bool(section_boost.get("enabled", True)),
            boost=float(section_boost.get("boost", 1.5)),
            min_chunks=int(section_boost.get("min_chunks", 2)),
        ),
        reranker=RerankerSettings(
            enabled=bool(reranker.get("enabled", False)),
            model_name=str(reranker.get("model_name", "BAAI/bge-reranker-base")),
            top_n=int(reranker.get("top_n", 50)),
        ),
    )


def _narrow_settings(narrow: dict) -> NarrowSettings:
    """Hard section filter knobs."""
    return NarrowSettings(
        hard_filter=bool(narrow.get("hard_filter", True)),
        min_chunks=int(narrow.get("min_chunks", 2)),
    )
