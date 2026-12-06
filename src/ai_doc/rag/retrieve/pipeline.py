"""One-call retrieve: find candidates, rerank, keep top k, filter, context."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from langchain_core.documents import Document

from ai_doc.rag.citations import assemble_context
from ai_doc.rag.config import RetrievalConfig
from ai_doc.rag.question import apply_hard_section_context_filter

from .indexes import SearchIndexes
from .rerank import rerank
from .search import find_candidates
from .top_k import keep_top_k

Ranked = list[tuple[Document, float]]

# Errors a retrieve step may raise; the caller gets RetrievalFailed with a partial.
RETRIEVE_ERRORS = (AttributeError, KeyError, TypeError, ValueError, RuntimeError)


@dataclass(frozen=True)
class Retrieval:
    """Ranked chunks, context, mode, warnings, diag, and rerank timing."""

    raw_results: Ranked = field(default_factory=list)
    mode: str | None = None
    warning: str | None = None
    diag: dict[str, int] = field(default_factory=dict)
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    retrieved_docs: list[Document] = field(default_factory=list)
    context: str = ""


class RetrievalFailed(Exception):
    """Carries what retrieval had already learned when one of its steps failed."""

    def __init__(self, cause: BaseException, partial: Retrieval) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.partial = partial


def retrieve(
    question: str,
    *,
    indexes: SearchIndexes,
    config: RetrievalConfig,
    strategy: str = "hybrid",
    limit: int | None = None,
    reranker: Callable[..., object] | None = None,
    hard_section_filter: bool = True,
    section_min_chunks: int = 2,
    use_page_separators: bool = False,
) -> Retrieval:
    """Retrieve: find the chunks and build the context the model reads.

    Story: one question becomes ranked pages and a context string.
    Steps: 1 find candidates, 2 rerank, 3 keep top k, 4 section filter, 5 context.
    Downstream: generate writes the answer from the returned context.
    """
    found = Retrieval()
    retrieval_started = time.perf_counter()
    try:
        # Step 1: find candidates (stage 1 search).
        candidate_limit = max(1, int(limit or config.top_k))
        candidates = find_candidates(
            question,
            strategy=strategy,
            indexes=indexes,
            config=config,
            limit=candidate_limit,
        )
        found = replace(found, diag=dict(candidates.diag))

        # Step 2: rerank (stage 2). Timer starts only when a reranker is passed.
        enable_reranker = reranker is not None
        started_at = time.perf_counter() if enable_reranker else None
        reranked = rerank(
            question,
            candidate_pool=candidates.ranked,
            mode=candidates.mode,
            enable_reranker=enable_reranker,
            rerank_predict=reranker,
            config=config,
        )

        # Step 3: keep top k, stop the rerank timer, tag similarity.
        top = keep_top_k(
            question,
            pool=reranked.ranked,
            mode=reranked.mode,
            reranker_warning=reranked.warning,
            config=config,
        )
        rerank_ms = (time.perf_counter() - started_at) * 1000.0 if started_at is not None else 0.0
        chunks = top.ranked
        for doc, score in chunks:
            doc.metadata["similarity"] = score
        found = replace(
            found,
            mode=top.mode,
            warning=top.warning or candidates.warning,
            rerank_ms=rerank_ms,
            retrieval_ms=(time.perf_counter() - retrieval_started) * 1000.0,
        )

        # Step 4: filter to the asked section when the question names one.
        in_section, section_warning = apply_hard_section_context_filter(
            question,
            chunks,
            all_chunks=indexes.chunks,
            top_k=config.top_k,
            enabled=hard_section_filter,
            min_chunks=section_min_chunks,
        )
        if section_warning:
            found = replace(
                found,
                warning=" · ".join(part for part in (found.warning, section_warning) if part),
                mode=f"{found.mode}_section_filtered",
            )

        # Step 5: build the context string the model reads.
        context = assemble_context(in_section, use_page_separators=use_page_separators)
        return replace(
            found,
            raw_results=chunks,
            retrieved_docs=[doc for doc, _score in in_section],
            context=context,
        )
    except RETRIEVE_ERRORS as error:
        raise RetrievalFailed(error, partial=found) from error
