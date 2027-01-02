"""Result types and errors for one retrieve call.

Story: retrieve returns ranked chunks, the model context, and what it learned if a step fails.
Steps: hold options, the retrieval record, the index types, and RetrievalFailed with a partial.
Downstream: generate reads context; the demo shows raw_results and diag.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

from ai_doc.chunking.chunk import Chunk

Ranked = list[tuple[Chunk, float]]

# Errors a retrieve step may raise; the caller gets RetrievalFailed with a partial.
RETRIEVE_ERRORS = (AttributeError, KeyError, TypeError, ValueError, RuntimeError)
HYBRID_STRATEGY = "hybrid"


@dataclass(frozen=True, kw_only=True)
class RetrieveOptions:
    """Optional knobs for one retrieve call."""

    strategy: str = HYBRID_STRATEGY
    limit: int | None = None
    hard_section_filter: bool = True
    section_min_chunks: int = 2
    use_page_separators: bool = False


@dataclass(frozen=True)
class Retrieval:
    """What one retrieve call returns for generate and for the demo UI."""

    context: str = ""  # Text the model reads
    raw_results: Ranked = field(default_factory=list)  # Top-k before section filter
    retrieved_docs: list[Chunk] = field(default_factory=list)  # After section filter
    mode: str | None = None  # How the ranking was built
    warning: str | None = None  # Soft warnings along the path
    diag: dict[str, int] = field(default_factory=dict)  # First-stage candidate counts
    retrieval_ms: float = 0.0  # Wall time through keep top k
    rerank_ms: float = 0.0  # Rerank plus keep top k when a reranker is on


class RetrievalFailed(Exception):
    """Carries what retrieval had already learned when one of its steps failed."""

    def __init__(self, cause: BaseException, partial: Retrieval) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.partial = partial


@dataclass(frozen=True)
class RankedPool:
    """Top-k chunks after rerank and keep top k, with mode and timing."""

    chunks: Ranked
    mode: str
    warning: str | None
    rerank_ms: float


@dataclass(frozen=True)
class FirstStageResult:
    """Dense or hybrid candidates before rerank and section routing."""

    ranked: list[tuple[Chunk, float]]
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

    ranked: list[tuple[Chunk, float]]
    mode: str
    warning: str | None

    def __iter__(self) -> Iterator[object]:
        yield self.ranked
        yield self.mode
        yield self.warning


@dataclass(frozen=True)
class RerankResult:
    """Pool after the optional cross-encoder pass, before keep-top-k."""

    ranked: list[tuple[Chunk, float]]
    mode: str
    warning: str | None


@dataclass(frozen=True)
class SearchIndexes:
    """FAISS, BM25, and the chunk list the first stage searches."""

    faiss: object
    bm25: object | None
    bm25_warning: str | None
    chunks: list[Chunk]
