"""Question, retrieve: reuse a saved search or find the chunks within the time limit.

Story: a stopped look-up already found its chunks, or this pass searches once.
Steps: reuse the saved search, or read the inputs, run engine retrieve under
the time limit, and save the result.
Downstream: handle_question publishes the chunks, then generate writes the answer.
"""

from __future__ import annotations

import functools
import threading

import streamlit as st

import ai_doc.retrieve as engine_retrieve
from ai_doc.index.bm25 import build_bm25_index
from ai_doc.retrieval_settings import RetrievalSettings
from ai_doc.retrieve.results import SearchIndexes
from question.answer_once import current_generation
from question.models import (
    AskKey,
    AskStart,
    LookUpClock,
    RetrievalFailed,
    Retrieved,
    SearchInputs,
)
from question.stage_log import log_ask_stage
from question.timeout import AskTimeoutError, run_with_timeout
from setup.session import (
    BM25_STATE,
    CHUNKS,
    ENABLE_RERANKER,
    LAST_RETRIEVAL_MODE,
    RETRIEVAL_STRATEGY,
    USE_PAGE_SEPARATORS,
    VECTOR_STORE,
)
from setup.settings import DemoSettings

_SEARCH_LOCK = threading.Lock()
_SAVED_SEARCH: dict[AskKey, tuple[int, Retrieved]] = {}


def retrieve(
    attempt: AskStart,
    *,
    settings: DemoSettings,
    clock: LookUpClock,
) -> Retrieved:
    """Reuse the search a rerun already finished, or run it within the time limit.

    Story: a stopped look-up already found its chunks; reuse them.
    Steps: peek the saved search, or search once and save the result.
    Downstream: handle_question publishes the chunks and then generates.
    """
    # Step 1: a stopped look-up already found its chunks.
    saved = load_saved_search(attempt)
    if saved is not None:
        return saved
    # Step 2: search once within the time limit, then save for a rerun.
    retrieved = _within_time_limit(attempt.question, settings=settings, clock=clock)
    save_search(attempt, retrieved)
    return retrieved


def load_saved_search(attempt: AskStart) -> Retrieved | None:
    """Return a stashed search when this pass is resuming; otherwise None.

    Story: a stopped look-up already found its chunks; reuse them.
    Steps: peek only while resuming, then rebuild the Retrieved result.
    Downstream: ``retrieve`` returns without searching again.
    """
    if not attempt.resuming:
        return None
    with _SEARCH_LOCK:
        item = _SAVED_SEARCH.get(attempt.ask_key)
        if item is None or current_generation(attempt.ask_key) != item[0]:
            return None
        saved = item[1]
    return Retrieved(
        raw_results=list(saved.raw_results),
        mode=saved.mode,
        warning=saved.warning,
        diag=dict(saved.diag or {}),
        retrieval_ms=float(saved.retrieval_ms or 0.0),
        rerank_ms=float(saved.rerank_ms or 0.0),
        retrieved_docs=list(saved.retrieved_docs),
        context=str(saved.context or ""),
    )


def save_search(attempt: AskStart, retrieved: Retrieved) -> None:
    """Stash a fresh search and log that retrieval finished.

    Story: the next pass can skip the search if Streamlit stops mid look-up.
    Steps: remember the result, then log retrieval_done with the same fields.
    Downstream: a resumed look-up reads this stash via ``load_saved_search``.
    """
    with _SEARCH_LOCK:
        if current_generation(attempt.ask_key) == attempt.generation:
            _SAVED_SEARCH[attempt.ask_key] = (attempt.generation, retrieved)
    log_ask_stage(
        "retrieval_done",
        attempt=attempt.log_id,
        elapsed_ms=retrieved.retrieval_ms,
        chunks=len(retrieved.raw_results),
        mode=retrieved.mode,
    )


def publish_retrieval(question: str, retrieved: Retrieved) -> Retrieved:
    """Write the look-up mode into session for the rest of this question.

    Story: a later step can mark that the context guard skipped the model.
    Steps: store the mode, then hand the result back.
    Downstream: generate can append ``_context_guard`` to ``last_retrieval_mode``.
    """
    del question
    # Step 1: the mode this search used. This write is the yield point
    # after search and before generate.
    st.session_state[LAST_RETRIEVAL_MODE] = retrieved.mode
    return retrieved


def read_search_inputs(settings: DemoSettings) -> SearchInputs:
    """Search settings and indexes a fresh search needs, read once.

    Story: strategy, FAISS, chunks, BM25, and reranker flags for one look-up.
    Steps: read the session, ensure BM25, pack the search settings.
    Downstream: ``retrieve`` passes these into ``engine_retrieve.retrieve``.
    """
    enable_reranker = st.session_state[ENABLE_RERANKER]
    chunks = st.session_state[CHUNKS] or []
    bm25_index, bm25_warning = cached_bm25_index()
    indexes = SearchIndexes(
        faiss=st.session_state[VECTOR_STORE],
        bm25=bm25_index,
        bm25_warning=bm25_warning,
        chunks=chunks,
    )
    return SearchInputs(
        strategy=st.session_state[RETRIEVAL_STRATEGY],
        indexes=indexes,
        enable_reranker=enable_reranker,
        use_page_separators=bool(st.session_state[USE_PAGE_SEPARATORS]),
    )


def cached_bm25_index() -> tuple[object | None, str | None]:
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


@st.cache_resource(show_spinner=False)
def cross_encoder(model_name: str):
    """Cache cross-encoder reranker model."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def _within_time_limit(
    question: str,
    *,
    settings: DemoSettings,
    clock: LookUpClock,
) -> Retrieved:
    """Run engine retrieve once under the ask time budget.

    Story: one question becomes ranked chunks and a context string.
    Steps: read the search inputs, prepare one engine retrieve, then run it
    within the ask time limit.
    Downstream: retrieve saves the result.
    """
    # Step 1: read the search inputs (indexes, strategy, reranker on or off).
    search = read_search_inputs(settings)
    # Step 2: prepare one engine retrieve call from the retrieval settings.
    retrieve_once = functools.partial(
        engine_retrieve.retrieve,
        question,
        indexes=search.indexes,
        settings=_retrieval_settings(search, settings),
        use_page_separators=search.use_page_separators,
        load_reranker=cross_encoder,
    )
    # Step 3: run it once within the ask time limit, or raise RetrievalFailed.
    try:
        return run_with_timeout(retrieve_once, clock.seconds_left())
    except AskTimeoutError as error:
        raise RetrievalFailed(error, partial=Retrieved()) from error


def _retrieval_settings(search: SearchInputs, settings: DemoSettings) -> RetrievalSettings:
    """Pack the demo search knobs into the engine retrieval settings."""
    return RetrievalSettings(
        config=settings.search.retrieval_config,
        strategy=search.strategy,
        reranker_enabled=search.enable_reranker,
        reranker_model_name=settings.search.reranker_model_name,
        hard_context_filter=settings.search.hard_context_filter,
        context_min_chunks=settings.search.context_min_chunks,
        context_sufficiency_guard=settings.search.context_guard,
    )
