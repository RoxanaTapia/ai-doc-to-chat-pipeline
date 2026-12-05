"""Shared, models: frozen ask-path types and timing, so retrieve and generate avoid cycles."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from langchain_core.documents import Document
from streamlit.delta_generator import DeltaGenerator

from ai_doc.rag.retrieve import SearchIndexes
from shared.runtime import AskTimeoutError, remaining_timeout

AskKey = tuple[str, str]
Ranked = list[tuple[Document, float]]

# A look-up that raises one of these stores a retrieval failure instead of crashing.
LOOKUP_ERRORS = (AskTimeoutError, AttributeError, KeyError, TypeError, ValueError, RuntimeError)


@dataclass(frozen=True)
class PageSlots:
    """The three Streamlit slots Phase D paints into for one page run."""

    status: DeltaGenerator
    chips: DeltaGenerator
    answers: DeltaGenerator


@dataclass(frozen=True)
class AskStart:
    """Which attempt this pass runs, and whether it resumes a stopped one."""

    question: str
    ask_key: AskKey
    generation: int
    resuming: bool


@dataclass(frozen=True)
class RetrievalKnobs:
    """Session knobs read once at the start of a look-up."""

    strategy: str
    indexes: SearchIndexes
    candidate_limit: int
    enable_reranker: bool
    use_page_separators: bool


@dataclass(frozen=True)
class Retrieved:
    """Ranked chunks and the context built from them."""

    raw_results: Ranked = field(default_factory=list)
    mode: str | None = None
    warning: str | None = None
    diag: dict[str, int] = field(default_factory=dict)
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    retrieved_docs: list[Document] = field(default_factory=list)
    context: str = ""


@dataclass(frozen=True)
class Ranking:
    """Top-k chunks after rerank and trim, with the mode and timing."""

    chunks: Ranked
    mode: str
    warning: str | None
    rerank_ms: float


@dataclass(frozen=True)
class SectionFilter:
    """Chunks kept after the asked-for section filter, plus any warning."""

    chunks: Ranked
    warning: str | None


@dataclass(frozen=True)
class Generated:
    """What the guard, cap, or model produced."""

    answer: str | None = None
    generation_ms: float = 0.0
    usage_blocked: bool = False
    error: BaseException | None = None


@dataclass(frozen=True)
class LookUp:
    """One finished look-up, successful or not."""

    retrieved: Retrieved
    generated: Generated
    retrieval_error: BaseException | None = None


@dataclass(frozen=True)
class LookUpClock:
    """Wall and retrieval clocks for one look-up, plus the ask timeout budget."""

    total_start: float
    retrieval_start: float
    timeout_s: float

    @classmethod
    def start(cls, total_start: float, *, timeout_s: float) -> LookUpClock:
        """Freeze the retrieval start at the same moment as today's look-up."""
        return cls(
            total_start=total_start,
            retrieval_start=time.perf_counter(),
            timeout_s=timeout_s,
        )

    def seconds_left(self) -> float:
        """Seconds still inside the ask time budget (same as remaining_timeout)."""
        return remaining_timeout(self.total_start, self.timeout_s)


class RetrievalFailed(Exception):
    """Carries what retrieval had already learned when one of its steps failed."""

    def __init__(self, cause: BaseException, partial: Retrieved) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.partial = partial


def elapsed_ms(started: float) -> float:
    """Milliseconds since a perf_counter start time."""
    return (time.perf_counter() - started) * 1000.0
