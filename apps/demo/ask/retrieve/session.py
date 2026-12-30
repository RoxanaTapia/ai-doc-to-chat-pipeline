"""Ask, retrieve: the one saved search a stopped look-up can reuse.

Guarantees: a finished search is stored once, keyed by attempt. A resume
reads that stash and does not search or log retrieval_done again. Session
state only records the mode the rest of the page already reads.
"""

from __future__ import annotations

import threading

import streamlit as st

from ask.answer_once import current_generation
from ask.models import AskStart, Retrieved
from ask.stage_log import log_ask_stage
from setup.session_keys import LAST_RETRIEVAL_MODE

_SEARCH_LOCK = threading.Lock()
_SAVED_SEARCH: dict[tuple[str, str], tuple[int, Retrieved]] = {}


def load_saved_search(attempt: AskStart) -> Retrieved | None:
    """Return a stashed search when this pass is resuming; otherwise None.

    Story: a stopped ask already found its chunks; reuse them.
    Steps: peek only while resuming, then rebuild the Retrieved result.
    Downstream: ``retrieve_chunks`` publishes and returns without searching again.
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

    Story: the next pass can skip the search if Streamlit stops mid-ask.
    Steps: remember the result, then log retrieval_done with the same fields.
    Downstream: a resumed look-up reads this stash via ``load_saved_search``.
    """
    with _SEARCH_LOCK:
        if current_generation(attempt.ask_key) == attempt.generation:
            _SAVED_SEARCH[attempt.ask_key] = (attempt.generation, retrieved)
    log_ask_stage(
        "retrieval_done",
        question=attempt.question,
        elapsed_ms=retrieved.retrieval_ms,
        chunks=len(retrieved.raw_results),
        mode=retrieved.mode,
    )


def publish_retrieval(question: str, retrieved: Retrieved) -> Retrieved:
    """Write the look-up mode into session for the rest of this ask.

    Story: a later step can mark that the context guard skipped the model.
    Steps: store the mode, then hand the result back.
    Downstream: generate can append ``_context_guard`` to ``last_retrieval_mode``.
    """
    del question
    # Step 1: the mode this search used. This write is the yield point
    # after search and before generate.
    st.session_state[LAST_RETRIEVAL_MODE] = retrieved.mode
    return retrieved
