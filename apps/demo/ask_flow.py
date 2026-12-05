"""One look-up: retrieve, context guard, usage cap, generate, then store and rerun.

Each phase takes its inputs as arguments and returns a frozen result. Session
writes stay where the old inline path made them: a write is a yield point for
a pending Ask rerun, so its place relative to the stash and the logs matters.
"""

from __future__ import annotations

import html
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

import streamlit as st
import yaml
from streamlit.delta_generator import DeltaGenerator
from streamlit.runtime.scriptrunner import (
    ScriptRunContext,
    add_script_run_ctx,
    get_script_run_ctx,
)
from streamlit.runtime.scriptrunner_utils.exceptions import RerunException, StopException

from ai_doc.rag import load_generation_config
from ai_doc.rag.citations import visitor_refusal_answer
from ai_doc.rag.question import extract_target_section
from answer_cards import _append_chat_message, _keep_earlier_answers
from ask_models import (
    LOOKUP_ERRORS,
    AskKey,
    AskStart,
    Generated,
    LookUp,
    RetrievalFailed,
    Retrieved,
    elapsed_ms,
)
from ask_runtime import (
    AskTimeoutError,
    current_generation,
    log_ask_stage,
    open_generation,
)
from document.status import _chat_blocked_user_message, paint_status
from generate_step import answer_from_context, generation_failure_reason
from page_copy import _CLIENT_COPY
from question.form import finish_ask
from question.queue import note_started, user_turn_open
from retrieve_step import publish_retrieval, retrieval_inputs, retrieve_or_resume
from setup.session_keys import (
    ASK_INFLIGHT,
    DEVELOPER_MODE,
    DUMMY_GENERATOR_ONLY,
    ENABLE_RERANKER,
    LAST_ANSWER,
    LAST_GENERATION_ERROR,
    LAST_RETRIEVAL_METRICS,
    LAST_RETRIEVAL_MODE,
    MESSAGES,
    QUEUED_QUESTION,
    RETRIEVAL_STRATEGY,
)
from setup.settings import DemoSettings
from sources_panel import (
    _build_sources_payload,
    _dev_panel_title,
    _question_preview,
    _remember_response_timing,
)

DEFAULT_ASK_TIMEOUT_S = 90.0
MIN_ASK_TIMEOUT_S = 1.0
WORKING_TIMER_TICK_S = 0.12
WORKING_TIMER_JOIN_S = 5.0

RETRIEVAL_FAILED_REPLY = "I couldn't retrieve relevant document chunks right now. Please try again."
NO_ANSWER_FALLBACK = "I could not generate an answer at this time. Please try again."
GENERATION_FAILED_PREFIX = "I couldn't generate an answer right now."
EMPTY_QUESTION_REPLY = "Please enter a non-empty question."


@dataclass(frozen=True)
class BusySurface:
    """Placeholders under the question while the look-up runs."""

    timer_placeholder: DeltaGenerator
    typing_slot: DeltaGenerator
    stop_timer: threading.Event
    script_ctx: ScriptRunContext | None
    started: float


@dataclass(frozen=True)
class Reply:
    """The assistant message a successful look-up stores."""

    message: str
    sources: list[dict]
    timing: dict[str, float] | None
    target_section: str | None
    eval_context: str | None


def _ask_timeout_seconds() -> float:
    """Wall-clock cap for one look-up; matches generation.timeout_seconds."""
    try:
        configured = load_generation_config().get("timeout_seconds", DEFAULT_ASK_TIMEOUT_S)
        return max(MIN_ASK_TIMEOUT_S, float(configured))
    except (FileNotFoundError, OSError, yaml.YAMLError, TypeError, ValueError, KeyError):
        return DEFAULT_ASK_TIMEOUT_S


def _ask_key(question: str) -> AskKey:
    """Stash key for this browser session and question."""
    ctx = get_script_run_ctx()
    session_id = str(getattr(ctx, "session_id", "") or "")
    return session_id, (question or "").strip()


@contextmanager
def interrupted_ask(question: str) -> Iterator[None]:
    """Log a Streamlit stop that is not an Exception, then let the rerun proceed.

    ``RerunException`` and ``StopException`` inherit from BaseException, so the
    look-up's ``except Exception`` handlers never see them and nothing is logged.
    ``st.rerun()`` after the reply is stored raises too; that pass is the paint,
    and the question is no longer in flight.
    """
    try:
        yield
    except (RerunException, StopException) as exc:
        inflight = (st.session_state.get(ASK_INFLIGHT) or "").strip()
        queued = (st.session_state.get(QUEUED_QUESTION) or "").strip()
        if question and (inflight == question or queued == question):
            log_ask_stage("interrupted", question=question, reason=type(exc).__name__)
        raise


def begin_ask(question: str) -> AskStart:
    """Open a new attempt, or pick up the one a rerun stopped mid look-up."""
    ask_key = _ask_key(question)
    resuming = (st.session_state.get(ASK_INFLIGHT) or "").strip() == question
    if resuming:
        # The previous pass was stopped mid look-up (Ask's rerun). Finish it
        # once. Do not treat that pass's in-flight mark as a second question.
        log_ask_stage("abandoned", question=question, reason="unfinished")
        generation = current_generation(ask_key)
        if generation is None:
            generation = open_generation(ask_key)
    else:
        note_started(st.session_state, question)
        generation = open_generation(ask_key)
    return AskStart(question=question, ask_key=ask_key, generation=generation, resuming=resuming)


def _show_answering(
    question: str,
    *,
    chip_slot: DeltaGenerator,
    answers_slot: DeltaGenerator,
    status_slot: DeltaGenerator,
) -> None:
    """Clear the chips, keep earlier cards, add the user turn, and go busy."""
    chip_slot.empty()
    _keep_earlier_answers(answers_slot)
    if not user_turn_open(st.session_state[MESSAGES], question):
        _append_chat_message("user", question)
    paint_status(status_slot, "answering", _CLIENT_COPY["doc_answering"])


def _open_busy_surface(question: str) -> BusySurface:
    """Echo the question and put the typing line under it."""
    st.markdown(
        f'<p class="app-answer-q">{html.escape(question)}</p>',
        unsafe_allow_html=True,
    )
    timer_placeholder = st.empty()
    stop_timer = threading.Event()
    script_ctx = get_script_run_ctx()
    started = time.perf_counter()
    typing_slot = st.empty()
    typing_slot.markdown(
        f'<p class="app-typing">{html.escape(_CLIENT_COPY["doc_answering"])}'
        '<span class="app-typing-dots"></span></p>',
        unsafe_allow_html=True,
    )
    return BusySurface(
        timer_placeholder=timer_placeholder,
        typing_slot=typing_slot,
        stop_timer=stop_timer,
        script_ctx=script_ctx,
        started=started,
    )


def _working_timer_loop(surface: BusySurface) -> None:
    if surface.script_ctx is not None:
        add_script_run_ctx(threading.current_thread(), surface.script_ctx)
    t0 = time.perf_counter()
    while not surface.stop_timer.wait(WORKING_TIMER_TICK_S):
        elapsed = time.perf_counter() - t0
        surface.timer_placeholder.caption(f"Working… {elapsed:.1f}s")


def _start_working_timer(surface: BusySurface) -> threading.Thread | None:
    """Developers get a live seconds counter; visitors only see the typing line."""
    script_ctx = surface.script_ctx
    if script_ctx is not None and st.session_state.developer_mode:
        timer_thread = threading.Thread(
            target=_working_timer_loop,
            args=(surface,),
            daemon=True,
            name="thinking-timer",
        )
        timer_thread.start()
        return timer_thread
    return None


def _run_busy(surface: BusySurface, work: Callable[[], LookUp]) -> LookUp:
    """Run the look-up under the busy line; clear it here only when the look-up raised."""
    timer_thread = _start_working_timer(surface)
    try:
        return work()
    finally:
        if timer_thread is not None:
            surface.stop_timer.set()
            timer_thread.join(timeout=WORKING_TIMER_JOIN_S)
        # Clear the busy line only when this try is failing. empty() is a
        # yield point: doing it before the reply is stored lets a second
        # Enter/Ask rerun drop the answer. The success path clears below.
        if sys.exc_info()[0] is not None:
            surface.typing_slot.empty()
            surface.timer_placeholder.empty()


def _look_up(start: AskStart, *, settings: DemoSettings, total_start: float) -> LookUp:
    """Retrieve, then let the guard, the cap, or the model answer.

    Story: one question becomes ranked chunks, a context, and an answer.
    Steps: read the knobs, retrieve (or reuse a stashed retrieval), then
    decide guard, cap, or model.
    Downstream: ``_store_reply`` turns the result into a chat message. A
    failure in any step comes back as a retrieval error, not an exception.
    """
    retrieval_start = time.perf_counter()
    retrieved = Retrieved()
    try:
        # Step 1: knobs for this look-up.
        inputs = retrieval_inputs(settings)
        dummy_mode = st.session_state[DUMMY_GENERATOR_ONLY]
        timeout_seconds = _ask_timeout_seconds()
        # Step 2: retrieve, or reuse what an interrupted pass already found.
        retrieved = retrieve_or_resume(
            start,
            inputs=inputs,
            settings=settings,
            retrieval_start=retrieval_start,
            total_start=total_start,
            timeout_seconds=timeout_seconds,
        )
        # Step 3: context guard, usage cap, then the model.
        generated = answer_from_context(
            start,
            retrieved=retrieved,
            settings=settings,
            dummy_mode=dummy_mode,
            total_start=total_start,
            timeout_seconds=timeout_seconds,
        )
    except RetrievalFailed as failed:
        return _failed_look_up(start.question, failed.partial, failed.cause, retrieval_start)
    except LOOKUP_ERRORS as exc:
        return _failed_look_up(start.question, retrieved, exc, retrieval_start)
    return LookUp(retrieved=retrieved, generated=generated)


def _failed_look_up(
    question: str,
    retrieved: Retrieved,
    exc: BaseException,
    retrieval_start: float,
) -> LookUp:
    """The one error handler for the look-up: log, clear the last retrieval, keep diagnostics."""
    retrieval_ms = elapsed_ms(retrieval_start)
    log_ask_stage("error", question=question, elapsed_ms=retrieval_ms, reason=type(exc).__name__)
    failed = replace(
        retrieved,
        raw_results=[],
        mode="retrieval_failed",
        retrieval_ms=retrieval_ms,
        retrieved_docs=[],
        context="",
    )
    publish_retrieval(question, failed)
    st.session_state[LAST_ANSWER] = None
    return LookUp(retrieved=failed, generated=Generated(), retrieval_error=exc)


def _retrieval_metrics(look_up: LookUp, *, total_ms: float) -> dict[str, Any]:
    retrieved = look_up.retrieved
    return {
        "strategy": st.session_state[RETRIEVAL_STRATEGY],
        "mode": st.session_state[LAST_RETRIEVAL_MODE],
        "reranker_enabled": st.session_state[ENABLE_RERANKER],
        "retrieved_chunks": len(retrieved.raw_results),
        "context_chars": len(retrieved.context),
        "retrieval_ms": round(retrieved.retrieval_ms, 1),
        "rerank_ms": round(retrieved.rerank_ms, 1),
        "generation_ms": round(look_up.generated.generation_ms, 1),
        "total_ms": round(total_ms, 1),
        **retrieved.diag,
    }


def _show_look_up_details(
    look_up: LookUp,
    *,
    question: str,
    total_ms: float,
    settings: DemoSettings,
) -> None:
    """Remember the metrics; developers also get the warning and three expanders."""
    retrieved = look_up.retrieved
    if retrieved.warning and st.session_state[DEVELOPER_MODE]:
        st.caption(retrieved.warning)
    st.session_state[LAST_RETRIEVAL_METRICS] = _retrieval_metrics(look_up, total_ms=total_ms)
    if not st.session_state[DEVELOPER_MODE]:
        return
    query_preview = _question_preview(question)
    if st.session_state[LAST_RETRIEVAL_METRICS]:
        _render_metrics_panel(query_preview, warning=retrieved.warning)
    _render_context_panel(query_preview, retrieved=retrieved, top_k=settings.retrieval_config.top_k)
    _render_raw_chunks_panel(query_preview, retrieved=retrieved)


def _render_metrics_panel(query_preview: str, *, warning: str | None) -> None:
    with st.expander(
        _dev_panel_title("Retrieval metrics (last run)", query_preview, fallback="live"),
        expanded=False,
    ):
        metrics = st.session_state[LAST_RETRIEVAL_METRICS]
        st.markdown(
            f"- strategy: `{metrics['strategy']}`  \n"
            f"- mode: `{metrics['mode']}`  \n"
            f"- reranker enabled: `{metrics['reranker_enabled']}`  \n"
            f"- candidates (dense/sparse/fused): "
            f"`{metrics.get('dense_candidates', 0)}` / "
            f"`{metrics.get('sparse_candidates', 0)}` / "
            "`"
            f"{metrics.get('fused_candidates', metrics.get('dense_candidates', 0))}"
            "`"
            "  \n"
            f"- selected before rerank: "
            f"`{metrics.get('selected_before_rerank', 0)}`  \n"
            f"- retrieved chunks: `{metrics['retrieved_chunks']}`  \n"
            f"- context chars: `{metrics['context_chars']}`  \n"
            f"- timing ms (retrieval/rerank/generation/total): "
            f"`{metrics['retrieval_ms']}` / `{metrics['rerank_ms']}` / "
            f"`{metrics['generation_ms']}` / `{metrics['total_ms']}`"
        )
        if warning:
            st.caption(f"Retrieval warning: {warning}")


def _render_context_panel(query_preview: str, *, retrieved: Retrieved, top_k: int) -> None:
    with st.expander(
        _dev_panel_title("Exact context fed to LLM", query_preview, fallback="live"),
        expanded=False,
    ):
        st.code(retrieved.context, language="text")
        chunk_count = len(retrieved.raw_results)
        st.caption(f"• {chunk_count} chunks • {len(retrieved.context)} chars · top-k={top_k}")


def _render_raw_chunks_panel(query_preview: str, *, retrieved: Retrieved) -> None:
    with st.expander(
        _dev_panel_title("Retrieved raw chunks + scores", query_preview, fallback="live"),
        expanded=False,
    ):
        for i, (doc, _raw_score) in enumerate(retrieved.raw_results, start=1):
            similarity = doc.metadata.get("similarity")
            score = round(similarity, 3) if isinstance(similarity, (float, int)) else "N/A"
            st.markdown(
                f"**Chunk {i}** (similarity score: {score})  \n"
                f"Page: {doc.metadata.get('page', '?')}"
            )
            st.code(doc.page_content, language="text")


def _store_reply(
    look_up: LookUp,
    *,
    question: str,
    total_ms: float,
    surface: BusySurface,
    status_slot: DeltaGenerator,
    settings: DemoSettings,
) -> None:
    """Route the look-up to the failure or answer store. Both end in ``st.rerun()``."""
    timing_payload = {
        "total_ms": total_ms,
        "retrieval_ms": look_up.retrieved.retrieval_ms,
        "generation_ms": look_up.generated.generation_ms,
    }
    timing = timing_payload if total_ms > 0 else None
    retrieval_error = look_up.retrieval_error
    generation_error = look_up.generated.error
    if isinstance(retrieval_error, AskTimeoutError):
        generation_error = retrieval_error
        retrieval_error = None
    if retrieval_error is not None:
        _store_failure(
            question,
            message=RETRIEVAL_FAILED_REPLY,
            status_text=RETRIEVAL_FAILED_REPLY,
            timing=timing,
            surface=surface,
            status_slot=status_slot,
        )
    elif generation_error is not None:
        reason = _record_generation_error(generation_error)
        _store_failure(
            question,
            message=f"{GENERATION_FAILED_PREFIX} {reason}",
            status_text=reason,
            timing=timing,
            surface=surface,
            status_slot=status_slot,
        )
    else:
        _store_answer(look_up, question=question, timing=timing, surface=surface, settings=settings)


def _record_generation_error(exc: BaseException) -> str:
    """Keep the short reason for the banner; the raw text stays in ``detail``."""
    st.session_state[LAST_ANSWER] = None
    if isinstance(exc, AskTimeoutError):
        reason = _CLIENT_COPY["doc_timeout"]
    else:
        reason, _ = generation_failure_reason(exc)
    st.session_state[LAST_GENERATION_ERROR] = {
        "user_reason": reason,
        "detail": str(exc),
    }
    return reason


def _store_failure(
    question: str,
    *,
    message: str,
    status_text: str,
    timing: dict[str, float] | None,
    surface: BusySurface,
    status_slot: DeltaGenerator,
) -> None:
    """Store a failed look-up as an assistant turn, show the error line, and rerun."""
    _remember_response_timing(timing)
    _append_chat_message(
        "assistant",
        message,
        timing=timing,
        for_question=question,
    )
    finish_ask(question)
    surface.typing_slot.empty()
    surface.timer_placeholder.empty()
    paint_status(status_slot, "error", status_text)
    st.rerun()


def _reply_for(
    look_up: LookUp,
    *,
    question: str,
    timing: dict[str, float] | None,
    settings: DemoSettings,
) -> Reply:
    if look_up.generated.usage_blocked:
        return Reply(
            message=_CLIENT_COPY["usage_cap"],
            sources=[],
            timing=None,
            target_section=None,
            eval_context=None,
        )
    message = visitor_refusal_answer(look_up.generated.answer or NO_ANSWER_FALLBACK, question)
    target_section = extract_target_section(question)
    sources = _build_sources_payload(
        look_up.retrieved.retrieved_docs,
        query=question,
        answer=message,
        display_max=settings.sources_display_max,
        preview_chars=settings.source_preview_chars,
    )
    return Reply(
        message=message,
        sources=sources,
        timing=timing,
        target_section=target_section,
        eval_context=look_up.retrieved.context if st.session_state[DEVELOPER_MODE] else None,
    )


def _store_answer(
    look_up: LookUp,
    *,
    question: str,
    timing: dict[str, float] | None,
    surface: BusySurface,
    settings: DemoSettings,
) -> None:
    """Store the answer (or the cap text) and rerun so the idle pass paints its card."""
    usage_blocked = look_up.generated.usage_blocked
    raw_results = look_up.retrieved.raw_results
    reply = _reply_for(look_up, question=question, timing=timing, settings=settings)
    _remember_response_timing(reply.timing)
    _append_chat_message(
        "assistant",
        reply.message,
        sources=reply.sources,
        timing=reply.timing,
        for_question=question,
        eval_context=reply.eval_context,
        target_section=reply.target_section,
        eval_chunk_count=None if usage_blocked else len(raw_results),
    )
    finish_ask(question)
    surface.typing_slot.empty()
    surface.timer_placeholder.empty()
    # Keep doc_status "answering" across this rerun. Painting "ready" here
    # cleared the busy line before the idle run could paint the new card.
    st.rerun()


def run_ask(
    question: str,
    *,
    settings: DemoSettings,
    status_slot: DeltaGenerator,
    chip_slot: DeltaGenerator,
    answers_slot: DeltaGenerator,
) -> None:
    """Answer one queued question and rerun so the idle pass paints its card.

    Story: the visitor asked; earlier cards stay up while this one is found.
    Steps: start or resume the attempt, go busy, look it up, show developer
    panels, then store the reply.
    Downstream: every branch ends in ``st.rerun()``. ``doc_status`` stays
    ``answering`` until ``paint_idle_answers`` has painted the new card.
    """
    with interrupted_ask(question):
        # Step 1: start this attempt, or resume one a rerun stopped.
        start = begin_ask(question)
        # Step 2: clear the chips, keep earlier cards, and go busy.
        _show_answering(
            question,
            chip_slot=chip_slot,
            answers_slot=answers_slot,
            status_slot=status_slot,
        )
        with st.container():
            # Step 3: the look-up, under the typing line.
            surface = _open_busy_surface(question)
            look_up = _run_busy(
                surface,
                lambda: _look_up(start, settings=settings, total_start=surface.started),
            )
            total_ms = elapsed_ms(surface.started)
            # Step 4: metrics, and the developer panels for this look-up.
            _show_look_up_details(look_up, question=question, total_ms=total_ms, settings=settings)
        # Step 5: store the reply and rerun.
        _store_reply(
            look_up,
            question=question,
            total_ms=total_ms,
            surface=surface,
            status_slot=status_slot,
            settings=settings,
        )


def answer_question(
    *,
    query: str | None,
    chat_ready: bool,
    uploaded_file,
    settings: DemoSettings,
    status_slot: DeltaGenerator,
    chip_slot: DeltaGenerator,
    answers_slot: DeltaGenerator,
) -> None:
    """Run the queued question, or say why it cannot run yet."""
    if query and query.strip() and chat_ready:
        run_ask(
            query.strip(),
            settings=settings,
            status_slot=status_slot,
            chip_slot=chip_slot,
            answers_slot=answers_slot,
        )
    elif query is not None and not chat_ready:
        paint_status(status_slot, "empty", _chat_blocked_user_message(uploaded_file))
    elif query is not None:
        paint_status(status_slot, "error", EMPTY_QUESTION_REPLY)
