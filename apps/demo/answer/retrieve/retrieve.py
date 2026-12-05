"""Phase D, retrieve: find the chunks that answer the question, then publish them."""

from __future__ import annotations

import streamlit as st

from setup.session_keys import (
    LAST_CONTEXT,
    LAST_QUERY,
    LAST_RAW_RESULTS,
    LAST_RETRIEVAL_MODE,
    LAST_RETRIEVED_DOCS,
)
from setup.settings import DemoSettings
from shared.models import AskStart, LookUpClock, Retrieved
from shared.runtime import log_ask_stage

from .knobs import read_retrieval_knobs
from .saved_search import load_saved_search, save_search
from .search import search_chunks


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


def publish_retrieval(question: str, retrieved: Retrieved) -> Retrieved:
    """Write the look-up's mode, chunks, and context into session for the page."""
    st.session_state[LAST_RETRIEVAL_MODE] = retrieved.mode
    st.session_state[LAST_RAW_RESULTS] = retrieved.raw_results
    st.session_state[LAST_QUERY] = question
    st.session_state[LAST_RETRIEVED_DOCS] = retrieved.retrieved_docs
    st.session_state[LAST_CONTEXT] = retrieved.context
    return retrieved
