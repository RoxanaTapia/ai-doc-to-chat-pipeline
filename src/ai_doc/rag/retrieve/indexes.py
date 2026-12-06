"""Indexes and result types the retrieve stages pass between them."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

from langchain_core.documents import Document


@dataclass(frozen=True)
class FirstStageResult:
    """Dense or hybrid candidates before rerank and section routing."""

    ranked: list[tuple[Document, float]]
    mode: str
    warning: str | None
    diag: Mapping[str, int]

    def __iter__(self) -> Iterator[object]:
        yield self.ranked
        yield self.mode
        yield self.warning
        yield self.diag


@dataclass(frozen=True)
class FinalizeResult:
    """Top-k pages after rerank, section boost, page cap, and dedupe."""

    ranked: list[tuple[Document, float]]
    mode: str
    warning: str | None

    def __iter__(self) -> Iterator[object]:
        yield self.ranked
        yield self.mode
        yield self.warning


@dataclass(frozen=True)
class RerankResult:
    """Pool after the optional cross-encoder pass, before keep-top-k."""

    ranked: list[tuple[Document, float]]
    mode: str
    warning: str | None


@dataclass(frozen=True)
class SearchIndexes:
    """FAISS, BM25, and the chunk list the first stage searches."""

    faiss: object
    bm25: object | None
    bm25_warning: str | None
    chunks: list[Document]
