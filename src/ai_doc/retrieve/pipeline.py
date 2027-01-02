"""Internal retrieve pipeline: find candidates, rank, narrow, then build context.

Story: meaning search and word search feed a ranking; a reranker may reshape
it; the asked section is kept; then the chunks become one context string.
Steps: find candidates, rank, narrow, then build context.
Downstream: generate answers from context; the demo shows raw_results and diag.

The public retrieve() lives in query.py. The retrieve types live in results.py.
The four steps live in steps.py.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from ai_doc.chunking.chunk import Chunk
from ai_doc.retrieval_settings import RetrievalConfig
from ai_doc.retrieve.context import assemble_context
from ai_doc.retrieve.section_filter import apply_hard_section_context_filter

from .indexes import FirstStageResult, SearchIndexes
from .rerank import rerank
from .results import (
    RETRIEVE_ERRORS,
    Ranked,
    RankedPool,
    Retrieval,
    RetrievalFailed,
    RetrieveOptions,
)
from .search import find_candidates
from .steps import (
    after_ranking,
    after_search,
    candidate_limit,
    narrow_to_section,
    rank,
    search_candidates,
    with_context,
)
from .top_k import keep_top_k

__all__ = [
    "RETRIEVE_ERRORS",
    "Ranked",
    "Retrieval",
    "RetrievalFailed",
    "RetrieveOptions",
    "RankedPool",
    "run_pipeline",
    "after_ranking",
    "after_search",
    "candidate_limit",
    "search_candidates",
    "narrow_to_section",
    "rank",
    "with_context",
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


def run_pipeline(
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
    and ``diag``. Public retrieve() builds the options, then calls this step.
    Raises: ``RetrievalFailed`` with everything learned before the failing step.
    """
    progress = Retrieval()
    started = time.perf_counter()
    try:
        # Step 1: find candidates.
        candidates = search_candidates(question, indexes=indexes, config=config, options=options)
        progress = after_search(progress, candidates)
        # Step 2: rank.
        ranked = rank(question, candidates, reranker=reranker, config=config)
        progress = after_ranking(progress, ranked, candidates, started=started)
        # Step 3: narrow to the asked section.
        progress, section_chunks = narrow_to_section(
            question, progress, ranked, indexes=indexes, config=config, options=options
        )
        # Step 4: build context.
        return with_context(progress, ranked, section_chunks, options=options)
    except RETRIEVE_ERRORS as error:
        raise RetrievalFailed(error, partial=progress) from error
