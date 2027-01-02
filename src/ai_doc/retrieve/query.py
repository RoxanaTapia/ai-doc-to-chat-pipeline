"""Retrieve the chunks that answer one question.

Story: a question, the indexes, and the retrieval settings become one Retrieval.
Steps: build the retrieve options, load the reranker when it is on, then run the pipeline.
Downstream: generate answers from ``Retrieval.context``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ai_doc.retrieval_settings import RetrievalSettings
from ai_doc.retrieve.indexes import SearchIndexes
from ai_doc.retrieve.pipeline import run_pipeline
from ai_doc.retrieve.results import Retrieval, RetrieveOptions

LoadReranker = Callable[[str], Any]
RerankPredict = Callable[..., object]


def retrieve(
    question: str,
    *,
    indexes: SearchIndexes,
    settings: RetrievalSettings,
    strategy: str | None = None,
    enable_reranker: bool | None = None,
    use_page_separators: bool = False,
    load_reranker: LoadReranker | None = None,
) -> Retrieval:
    """Find the chunks that answer one question.

    Story: settings become retrieve options and an optional reranker, then
    the pipeline runs. A caller may pass a cached cross-encoder loader.
    Streamlit caching stays outside this package.
    Steps: options, reranker, pipeline.
    Downstream: generate reads ``context``; the demo shows ``raw_results``.
    """
    rerank_on = settings.reranker_enabled if enable_reranker is None else enable_reranker
    # Step 1: the retrieve options for this search.
    options = retrieve_options(
        settings,
        strategy=strategy,
        enable_reranker=rerank_on,
        use_page_separators=use_page_separators,
    )
    # Step 2: the cross-encoder predict call, or None when rerank is off.
    reranker = reranker_predict(
        settings,
        enable_reranker=rerank_on,
        load_reranker=load_reranker,
    )
    # Step 3: one pipeline run for the whole recipe.
    return run_pipeline(
        question,
        indexes=indexes,
        config=settings.config,
        reranker=reranker,
        options=options,
    )


def retrieve_options(
    settings: RetrievalSettings,
    *,
    strategy: str | None = None,
    enable_reranker: bool | None = None,
    use_page_separators: bool = False,
) -> RetrieveOptions:
    """The retrieve options for one search."""
    rerank_on = settings.reranker_enabled if enable_reranker is None else enable_reranker
    return RetrieveOptions(
        strategy=settings.strategy if strategy is None else strategy,
        limit=_candidate_limit(settings, enable_reranker=rerank_on),
        hard_section_filter=settings.hard_context_filter,
        section_min_chunks=settings.context_min_chunks,
        use_page_separators=use_page_separators,
    )


def reranker_predict(
    settings: RetrievalSettings,
    *,
    enable_reranker: bool | None = None,
    load_reranker: LoadReranker | None = None,
) -> RerankPredict | None:
    """The cross-encoder predict call, or None when rerank is off."""
    rerank_on = settings.reranker_enabled if enable_reranker is None else enable_reranker
    if not rerank_on:
        return None
    loader = load_reranker if load_reranker is not None else _load_cross_encoder

    def predict(pairs: list[tuple[str, str]]) -> object:
        return loader(settings.reranker_model_name).predict(pairs)

    return predict


def _candidate_limit(settings: RetrievalSettings, *, enable_reranker: bool) -> int:
    """How many first-stage candidates this search asks for."""
    config = settings.config
    if enable_reranker:
        return max(config.top_k, config.reranker_top_n)
    return config.top_k


def _load_cross_encoder(model_name: str) -> Any:
    """Load the cross-encoder with no process cache. Callers may pass their own loader."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)
