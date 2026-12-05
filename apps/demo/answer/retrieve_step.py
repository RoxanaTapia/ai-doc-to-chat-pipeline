"""Phase D, retrieve: retrieve ranked chunks for one ask: knobs, first stage, resume, context."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import streamlit as st

from ai_doc.rag.citations import assemble_context
from ai_doc.rag.index import build_bm25_index
from ai_doc.rag.question import apply_hard_section_context_filter
from ai_doc.rag.retrieve import finalize_retrieval, first_stage_retrieval
from setup.session_keys import (
    BM25_STATE,
    CHUNKS,
    DUMMY_GENERATOR_ONLY,
    ENABLE_RERANKER,
    LAST_CONTEXT,
    LAST_QUERY,
    LAST_RAW_RESULTS,
    LAST_RETRIEVAL_MODE,
    LAST_RETRIEVED_DOCS,
    RETRIEVAL_STRATEGY,
    USE_PAGE_SEPARATORS,
    VECTOR_STORE,
)
from setup.settings import DemoSettings
from shared.models import (
    LOOKUP_ERRORS,
    AskStart,
    Ranked,
    RetrievalFailed,
    RetrievalInputs,
    Retrieved,
    elapsed_ms,
)
from shared.runtime import (
    log_ask_stage,
    peek_retrieval,
    remaining_timeout,
    remember_retrieval,
    run_with_timeout,
)


def retrieval_inputs(settings: DemoSettings) -> RetrievalInputs:
    enable_reranker = st.session_state[ENABLE_RERANKER]
    config = settings.retrieval_config
    candidate_limit = max(config.top_k, config.reranker_top_n) if enable_reranker else config.top_k
    bm25_index, bm25_warning = _ensure_bm25_index()
    return RetrievalInputs(
        strategy=st.session_state[RETRIEVAL_STRATEGY],
        vector_store=st.session_state[VECTOR_STORE],
        chunks=st.session_state[CHUNKS] or [],
        bm25_index=bm25_index,
        bm25_warning=bm25_warning,
        candidate_limit=candidate_limit,
        enable_reranker=enable_reranker,
        use_page_separators=bool(st.session_state[USE_PAGE_SEPARATORS]),
        dummy_mode=bool(st.session_state[DUMMY_GENERATOR_ONLY]),
    )


def _ensure_bm25_index() -> tuple[object | None, str | None]:
    """Build and cache BM25 index for the current chunk set."""
    chunks = st.session_state[CHUNKS] or []
    if st.session_state.get(BM25_STATE) is not None:
        state = st.session_state[BM25_STATE]
        if state.get("chunk_count") == len(chunks):
            return state.get("index"), None
    index, warning = build_bm25_index(chunks)
    if index is not None:
        st.session_state[BM25_STATE] = {"index": index, "chunk_count": len(chunks)}
    return index, warning


def retrieve_or_resume(
    start: AskStart,
    *,
    inputs: RetrievalInputs,
    settings: DemoSettings,
    retrieval_start: float,
    total_start: float,
    timeout_seconds: float,
) -> Retrieved:
    """Retrieve once per attempt; a resumed pass reuses the stashed result."""
    saved = peek_retrieval(start.ask_key) if start.resuming else None
    if not start.resuming:
        log_ask_stage("start", question=start.question)
    if saved is not None:
        # This pass is finishing a look-up that already retrieved.
        # Do not retrieve again, and do not log retrieval_done again.
        retrieved = _from_saved(saved)
        publish_retrieval(start.question, retrieved)
        return retrieved
    retrieved = _retrieve_fresh(
        start.question,
        inputs=inputs,
        settings=settings,
        retrieval_start=retrieval_start,
        total_start=total_start,
        timeout_seconds=timeout_seconds,
    )
    publish_retrieval(start.question, retrieved)
    remember_retrieval(start.ask_key, start.generation, _saved_payload(retrieved))
    log_ask_stage(
        "retrieval_done",
        question=start.question,
        elapsed_ms=retrieved.retrieval_ms,
        chunks=len(retrieved.raw_results),
        mode=retrieved.mode,
    )
    return retrieved


def _from_saved(saved: dict[str, Any]) -> Retrieved:
    return Retrieved(
        raw_results=list(saved["raw_results"]),
        mode=str(saved["mode"]),
        warning=saved.get("warning"),
        diag=dict(saved.get("diag") or {}),
        retrieval_ms=float(saved.get("retrieval_ms") or 0.0),
        rerank_ms=float(saved.get("rerank_ms") or 0.0),
        retrieved_docs=list(saved["retrieved_docs"]),
        context=str(saved.get("context") or ""),
    )


def publish_retrieval(question: str, retrieved: Retrieved) -> None:
    st.session_state[LAST_RETRIEVAL_MODE] = retrieved.mode
    st.session_state[LAST_RAW_RESULTS] = retrieved.raw_results
    st.session_state[LAST_QUERY] = question
    st.session_state[LAST_RETRIEVED_DOCS] = retrieved.retrieved_docs
    st.session_state[LAST_CONTEXT] = retrieved.context


def _retrieve_fresh(
    query: str,
    *,
    inputs: RetrievalInputs,
    settings: DemoSettings,
    retrieval_start: float,
    total_start: float,
    timeout_seconds: float,
) -> Retrieved:
    """Rank chunks for the question and build the context the model reads.

    Story: candidates, then rerank and trim, then a section filter, then context.
    Steps: each step below narrows the chunks the previous one returned.
    Downstream: a failing step raises ``RetrievalFailed`` with what was already
    known, so the developer metrics still show the diag and warnings.
    """
    # ``partial`` grows after each step so a failure keeps what was learned; one try spans them.
    partial = Retrieved()
    try:
        # Step 1: first-stage candidates on a worker, under the ask budget.
        first_stage = run_with_timeout(
            lambda: run_first_stage_retrieval(query, inputs=inputs, settings=settings),
            remaining_timeout(total_start, timeout_seconds),
        )
        partial = Retrieved(diag=dict(first_stage.diag))
        # Step 2: rerank (when on) and trim to top-k.
        raw_results, mode, reranker_warning, rerank_ms = finalize_retrieval_candidates(
            query,
            candidate_pool=first_stage.ranked,
            mode=first_stage.mode,
            enable_reranker=inputs.enable_reranker,
            settings=settings,
        )
        partial = replace(
            partial,
            mode=mode,
            warning=reranker_warning or first_stage.warning,
            rerank_ms=rerank_ms,
            retrieval_ms=elapsed_ms(retrieval_start),
        )
        for doc, score in raw_results:
            doc.metadata["similarity"] = score
        # Step 3: keep only the asked-for section when the question names one.
        context_results, filter_warning = apply_hard_section_context_filter(
            query,
            raw_results,
            all_chunks=inputs.chunks,
            top_k=settings.retrieval_config.top_k,
            enabled=settings.section_hard_context_filter,
            min_chunks=settings.section_context_min_chunks,
        )
        if filter_warning:
            partial = replace(
                partial,
                warning=" · ".join(part for part in (partial.warning, filter_warning) if part),
                mode=f"{partial.mode}_section_filtered",
            )
        # Step 4: the context the model reads.
        context = assemble_context(context_results, use_page_separators=inputs.use_page_separators)
        return replace(
            partial,
            raw_results=raw_results,
            retrieved_docs=[doc for doc, _score in context_results],
            context=context,
        )
    except LOOKUP_ERRORS as exc:
        raise RetrievalFailed(exc, partial) from exc


def run_first_stage_retrieval(query: str, *, inputs: RetrievalInputs, settings: DemoSettings):
    """First-stage hybrid or semantic candidates for one ask."""
    return first_stage_retrieval(
        query,
        strategy=inputs.strategy,
        vector_store=inputs.vector_store,
        chunks=inputs.chunks,
        bm25_index=inputs.bm25_index,
        bm25_warning=inputs.bm25_warning,
        config=settings.retrieval_config,
        candidate_limit=inputs.candidate_limit,
    )


def finalize_retrieval_candidates(
    query: str,
    *,
    candidate_pool: Ranked,
    mode: str,
    enable_reranker: bool,
    settings: DemoSettings,
) -> tuple[Ranked, str, str | None, float]:
    """Rerank and trim candidates; return ranked docs plus rerank elapsed ms."""

    def _rerank_predict(pairs):
        return _get_cross_encoder(settings.reranker_model_name).predict(pairs)

    rerank_predict = _rerank_predict if enable_reranker else None
    rerank_start = time.perf_counter() if rerank_predict is not None else None
    result = finalize_retrieval(
        query,
        candidate_pool=candidate_pool,
        mode=mode,
        enable_reranker=enable_reranker,
        rerank_predict=rerank_predict,
        config=settings.retrieval_config,
    )
    rerank_ms = elapsed_ms(rerank_start) if rerank_start is not None else 0.0
    return result.ranked, result.mode, result.warning, rerank_ms


@st.cache_resource(show_spinner=False)
def _get_cross_encoder(model_name: str):
    """Cache cross-encoder reranker model."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def _saved_payload(retrieved: Retrieved) -> dict[str, Any]:
    return {
        "raw_results": retrieved.raw_results,
        "mode": retrieved.mode,
        "warning": retrieved.warning,
        "diag": retrieved.diag,
        "retrieval_ms": retrieved.retrieval_ms,
        "rerank_ms": retrieved.rerank_ms,
        "retrieved_docs": retrieved.retrieved_docs,
        "context": retrieved.context,
    }
