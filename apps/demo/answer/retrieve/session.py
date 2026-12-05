"""Phase D, retrieve: what the search reads from and writes to Streamlit session."""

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
from shared.models import AskStart, Retrieved
from shared.runtime import log_ask_stage, peek_retrieval, remember_retrieval


def load_saved_search(attempt: AskStart) -> Retrieved | None:
    """Return a stashed search when this pass is resuming; otherwise None.

    Story: a stopped ask already found its chunks; reuse them.
    Steps: peek only while resuming, then rebuild the Retrieved result.
    Downstream: ``retrieve_chunks`` publishes and returns without searching again.
    """
    if not attempt.resuming:
        return None
    saved = peek_retrieval(attempt.ask_key)
    if saved is None:
        return None
    return _retrieved_from_saved(saved)


def save_search(attempt: AskStart, retrieved: Retrieved) -> None:
    """Stash a fresh search and log that retrieval finished.

    Story: the next pass can skip the search if Streamlit stops mid-ask.
    Steps: remember the payload, then log retrieval_done with the same fields.
    Downstream: a resumed look-up reads this stash via ``load_saved_search``.
    """
    remember_retrieval(attempt.ask_key, attempt.generation, _saved_payload(retrieved))
    log_ask_stage(
        "retrieval_done",
        question=attempt.question,
        elapsed_ms=retrieved.retrieval_ms,
        chunks=len(retrieved.raw_results),
        mode=retrieved.mode,
    )


def publish_retrieval(question: str, retrieved: Retrieved) -> Retrieved:
    """Write the look-up's mode, chunks, and context into session for the page."""
    st.session_state[LAST_RETRIEVAL_MODE] = retrieved.mode
    st.session_state[LAST_RAW_RESULTS] = retrieved.raw_results
    st.session_state[LAST_QUERY] = question
    st.session_state[LAST_RETRIEVED_DOCS] = retrieved.retrieved_docs
    st.session_state[LAST_CONTEXT] = retrieved.context
    return retrieved


def _retrieved_from_saved(saved: dict[str, Any]) -> Retrieved:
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


def _saved_payload(retrieved: Retrieved) -> dict[str, Any]:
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
