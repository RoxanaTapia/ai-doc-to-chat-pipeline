"""Phase D, retrieve: resume a stashed look-up, or run a fresh one and publish it."""

from __future__ import annotations

from typing import Any

import streamlit as st

from setup.session_keys import (
    LAST_CONTEXT,
    LAST_QUERY,
    LAST_RAW_RESULTS,
    LAST_RETRIEVAL_MODE,
    LAST_RETRIEVED_DOCS,
)
from setup.settings import DemoSettings
from shared.models import AskStart, LookUpClock, RetrievalInputs, Retrieved
from shared.runtime import log_ask_stage, peek_retrieval, remember_retrieval

from .inputs import retrieval_inputs
from .search import retrieve_fresh


def retrieve_chunks(
    attempt: AskStart,
    *,
    settings: DemoSettings,
    clock: LookUpClock,
) -> Retrieved:
    """Find the chunks that answer the question, or reuse a finished search.

    Story: read the session knobs, then retrieve once per attempt.
    Steps: knobs, then retrieve or resume.
    Downstream: ``generate_answer`` writes from the returned context.
    """
    # Step 1: knobs and indexes for this look-up.
    inputs = retrieval_inputs(settings)
    # Step 2: retrieve, or reuse what an interrupted pass already found.
    return retrieve_or_resume(
        attempt,
        inputs=inputs,
        settings=settings,
        clock=clock,
    )


def retrieve_or_resume(
    start: AskStart,
    *,
    inputs: RetrievalInputs,
    settings: DemoSettings,
    clock: LookUpClock,
) -> Retrieved:
    """Retrieve once per attempt; a resumed pass reuses the stashed result."""
    saved = peek_retrieval(start.ask_key) if start.resuming else None
    if not start.resuming:
        log_ask_stage("start", question=start.question)
    if saved is not None:
        # This pass is finishing a look-up that already retrieved.
        # Do not retrieve again, and do not log retrieval_done again.
        retrieved = from_saved(saved)
        publish_retrieval(start.question, retrieved)
        return retrieved
    retrieved = retrieve_fresh(
        start.question,
        inputs=inputs,
        settings=settings,
        clock=clock,
    )
    publish_retrieval(start.question, retrieved)
    remember_retrieval(start.ask_key, start.generation, saved_payload(retrieved))
    log_ask_stage(
        "retrieval_done",
        question=start.question,
        elapsed_ms=retrieved.retrieval_ms,
        chunks=len(retrieved.raw_results),
        mode=retrieved.mode,
    )
    return retrieved


def from_saved(saved: dict[str, Any]) -> Retrieved:
    """Rebuild a Retrieved result from the stash a stopped pass left behind."""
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
    """Write the look-up's mode, chunks, and context into session for the page."""
    st.session_state[LAST_RETRIEVAL_MODE] = retrieved.mode
    st.session_state[LAST_RAW_RESULTS] = retrieved.raw_results
    st.session_state[LAST_QUERY] = question
    st.session_state[LAST_RETRIEVED_DOCS] = retrieved.retrieved_docs
    st.session_state[LAST_CONTEXT] = retrieved.context


def saved_payload(retrieved: Retrieved) -> dict[str, Any]:
    """What a stopped ask stashes so the next pass can skip retrieve."""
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
