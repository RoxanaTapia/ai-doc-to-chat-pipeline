"""Ask, models: frozen ask-path types and timing, so retrieve and generate avoid cycles."""

from __future__ import annotations

import time
from dataclasses import dataclass

from streamlit.delta_generator import DeltaGenerator

from ai_doc.retrieve import Retrieval as Retrieved
from ai_doc.retrieve import RetrievalFailed as RetrievalFailed
from ai_doc.retrieve import SearchIndexes as SearchIndexes
from ask.timeout import AskTimeoutError, remaining_timeout

AskKey = tuple[str, str]

# A look-up that raises one of these stores a retrieval failure instead of crashing.
LOOKUP_ERRORS = (AskTimeoutError, AttributeError, KeyError, TypeError, ValueError, RuntimeError)


@dataclass(frozen=True)
class PageSlots:
    """The three Streamlit slots the tour paints into for one page run."""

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
    log_id: str = ""


@dataclass(frozen=True)
class SearchInputs:
    """Search settings and indexes read once for a fresh search."""

    strategy: str
    indexes: SearchIndexes
    candidate_limit: int
    enable_reranker: bool
    use_page_separators: bool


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
    started: float = 0.0

    def total_ms(self) -> float:
        """Milliseconds since this answer started."""
        return elapsed_ms(self.started)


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


def elapsed_ms(started: float) -> float:
    """Milliseconds since a perf_counter start time."""
    return (time.perf_counter() - started) * 1000.0
