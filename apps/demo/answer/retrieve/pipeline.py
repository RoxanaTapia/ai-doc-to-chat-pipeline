"""Phase D, retrieve: the retrieve story from knobs through context."""

from __future__ import annotations

from dataclasses import replace

from ai_doc.rag.citations import assemble_context
from setup.settings import DemoSettings
from shared.models import (
    LOOKUP_ERRORS,
    AskStart,
    LookUpClock,
    Ranking,
    RetrievalFailed,
    RetrievalKnobs,
    Retrieved,
    SectionFilter,
    elapsed_ms,
)
from shared.runtime import log_ask_stage

from .hybrid_search import hybrid_rrf_search
from .knobs import read_retrieval_knobs
from .narrow import filter_to_asked_section, keep_top_k
from .rerank import rerank
from .session import load_saved_search, publish_retrieval, save_search


def retrieve_chunks(
    attempt: AskStart,
    *,
    settings: DemoSettings,
    clock: LookUpClock,
) -> Retrieved:
    """Retrieve: find the chunks that answer the question.

    Story: read the knobs, reuse a finished search on resume, or search fresh.
    Steps: knobs, resume check, search and save.
    Downstream: ``generate_answer`` writes from the returned context.
    """
    # Step 1: the knobs for this search (strategy, store, BM25, reranker).
    knobs = read_retrieval_knobs(settings)
    # Step 2: a rerun reuses the search it already finished.
    saved = load_saved_search(attempt)
    if not attempt.resuming:
        log_ask_stage("start", question=attempt.question)
    if saved is not None:
        # This pass is finishing a look-up that already retrieved.
        # Do not retrieve again, and do not log retrieval_done again.
        return publish_retrieval(attempt.question, saved)
    # Step 3: search fresh, then save it in case the page reruns.
    retrieved = search_chunks(attempt.question, knobs=knobs, settings=settings, clock=clock)
    published = publish_retrieval(attempt.question, retrieved)
    save_search(attempt, retrieved)
    return published


def search_chunks(
    question: str,
    *,
    knobs: RetrievalKnobs,
    settings: DemoSettings,
    clock: LookUpClock,
) -> Retrieved:
    """Retrieve in five steps named for the RAG flow.

    Story: the question becomes ranked chunks and a context the model can read.
    Steps: 1 hybrid RRF search (stage 1), 2 rerank (stage 2), 3 keep top k,
    4 section filter, 5 context.
    Downstream: a failing step raises ``RetrievalFailed`` with what was already
    known, so the developer metrics still show the diag and warnings.
    """
    found = Retrieved()  # what a failure can still show
    try:
        # Step 1: hybrid RRF search (stage 1). FAISS plus BM25, merged with RRF.
        candidates = hybrid_rrf_search(question, knobs=knobs, settings=settings, clock=clock)
        found = Retrieved(diag=dict(candidates.diag))
        # Step 2: rerank (stage 2). The cross-encoder re-sorts the best candidates.
        reranked = rerank(question, candidates, knobs=knobs, settings=settings)
        # Step 3: keep the top k. Section boost, one-page cap, drop near-duplicates.
        top_k = keep_top_k(question, reranked, candidates=candidates, settings=settings)
        found = record_ranking(found, top_k, clock=clock)
        # Step 4: section filter, when the question names a section.
        in_section = filter_to_asked_section(question, top_k.chunks, knobs=knobs, settings=settings)
        found = record_section_filter(found, in_section)
        # Step 5: context. Join the chunks into the text the model reads.
        return add_context(found, ranking=top_k, in_section=in_section, knobs=knobs)
    except LOOKUP_ERRORS as error:
        raise RetrievalFailed(error, partial=found) from error


def record_ranking(found: Retrieved, ranking: Ranking, *, clock: LookUpClock) -> Retrieved:
    """Store mode, warning, and timings after keep top k."""
    return replace(
        found,
        mode=ranking.mode,
        warning=ranking.warning,
        rerank_ms=ranking.rerank_ms,
        retrieval_ms=elapsed_ms(clock.retrieval_start),
    )


def record_section_filter(found: Retrieved, in_section: SectionFilter) -> Retrieved:
    """Tag the mode and warning when the section filter kept a subset."""
    if not in_section.warning:
        return found
    return replace(
        found,
        warning=" · ".join(part for part in (found.warning, in_section.warning) if part),
        mode=f"{found.mode}_section_filtered",
    )


def add_context(
    found: Retrieved,
    *,
    ranking: Ranking,
    in_section: SectionFilter,
    knobs: RetrievalKnobs,
) -> Retrieved:
    """Join the kept chunks into the context string the model reads."""
    context = assemble_context(in_section.chunks, use_page_separators=knobs.use_page_separators)
    return replace(
        found,
        raw_results=ranking.chunks,
        retrieved_docs=[doc for doc, _score in in_section.chunks],
        context=context,
    )
