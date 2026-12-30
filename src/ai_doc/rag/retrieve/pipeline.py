"""One-call retrieve: find candidates, rank, narrow, then build context.

Story: meaning search and word search feed a ranking; a reranker may reshape
it; the asked section is kept; then the chunks become one context string.
Steps: find candidates, rank, narrow, then build context.
Downstream: generate answers from context; the demo shows raw_results and diag.

The retrieve types live in results.py. The four steps live in steps.py.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from ai_doc.rag.chunking.chunk import Chunk
from ai_doc.rag.config import RetrievalConfig
from ai_doc.rag.retrieve.context import assemble_context
from ai_doc.rag.retrieve.sections import apply_hard_section_context_filter

from .indexes import FirstStageResult, SearchIndexes
from .rerank import rerank
from .results import (
    RETRIEVE_ERRORS,
    Ranked,
    Retrieval,
    RetrievalFailed,
    RetrieveOptions,
    _RankedPool,
)
from .search import find_candidates
from .steps import (
    _after_ranking,
    _after_search,
    _candidate_limit,
    _find_candidates,
    _narrow_to_section,
    _rank,
    _with_context,
)
from .top_k import keep_top_k

__all__ = [
    "RETRIEVE_ERRORS",
    "Ranked",
    "Retrieval",
    "RetrievalFailed",
    "RetrieveOptions",
    "_RankedPool",
    "retrieve",
    "_after_ranking",
    "_after_search",
    "_candidate_limit",
    "_find_candidates",
    "_narrow_to_section",
    "_rank",
    "_with_context",
    "Chunk",
    "FirstStageResult",
    "RetrievalConfig",
    "SearchIndexes",
    "assemble_context",
    "apply_hard_section_context_filter",
    "find_candidates",
    "keep_top_k",
    "rerank",
]


def retrieve(
    question: str,
    *,
    indexes: SearchIndexes,
    config: RetrievalConfig,
    reranker: Callable[..., object] | None = None,
    options: RetrieveOptions = RetrieveOptions(),
) -> Retrieval:
    """Turn one question into the ranked chunks and the context the model reads.

    Story: meaning search and word search feed a ranking; a reranker may reshape
    it; the asked section is kept; then the chunks become one context string.
    Steps:
        1. Find candidates: meaning search plus word search, merged.
        2. Rank: rerank when a reranker is given, then keep the best top_k.
        3. Narrow: keep only the section the question asks about.
        4. Build context: join the chunks into the text the model reads.
    Downstream: generate answers from ``context``; the demo shows ``raw_results``
    and ``diag``.
    Raises: ``RetrievalFailed`` with everything learned before the failing step.
    """
    progress = Retrieval()
    started = time.perf_counter()
    try:
        # Step 1: Find candidates.
        candidates = _find_candidates(question, indexes=indexes, config=config, options=options)
        progress = _after_search(progress, candidates)
        # Step 2: Rank.
        ranked = _rank(question, candidates, reranker=reranker, config=config)
        progress = _after_ranking(progress, ranked, candidates, started=started)
        # Step 3: Narrow to the asked section.
        progress, section_chunks = _narrow_to_section(
            question, progress, ranked, indexes=indexes, config=config, options=options
        )
        # Step 4: Build context.
        return _with_context(progress, ranked, section_chunks, options=options)
    except RETRIEVE_ERRORS as error:
        raise RetrievalFailed(error, partial=progress) from error
