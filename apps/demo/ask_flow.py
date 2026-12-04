"""One look-up: retrieve, context guard, usage cap, generate, then store and rerun.

Each phase takes its inputs as arguments and returns a frozen result. Session
writes stay where the old inline path made them: a write is a yield point for
a pending Ask rerun, so its place relative to the stash and the logs matters.
"""

from __future__ import annotations

import html
import logging
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any

import streamlit as st
import yaml
from langchain_core.documents import Document
from streamlit.delta_generator import DeltaGenerator
from streamlit.runtime.scriptrunner import (
    ScriptRunContext,
    add_script_run_ctx,
    get_script_run_ctx,
)
from streamlit.runtime.scriptrunner_utils.exceptions import RerunException, StopException

import ai_doc.rag as rag
from ai_doc.rag import load_generation_config, resolve_llm_provider_name
from ai_doc.rag.citations import (
    INSUFFICIENT_CONTEXT_ANSWER,
    assemble_context,
    context_sufficient_for_query,
    visitor_refusal_answer,
)
from ai_doc.rag.index import build_bm25_index
from ai_doc.rag.question import apply_hard_section_context_filter, extract_target_section
from ai_doc.rag.retrieve import finalize_retrieval, first_stage_retrieval
from answer_cards import _append_chat_message, _keep_earlier_answers
from api_client import api_base_url, chat_via_api
from ask_form import finish_ask
from ask_queue import note_started, user_turn_open
from ask_runtime import (
    AskTimeoutError,
    call_with_stage_timeout,
    current_generation,
    generation_pending,
    invalidate_answer,
    log_ask_stage,
    open_generation,
    peek_answer,
    peek_retrieval,
    remaining_timeout,
    remember_answer,
    remember_retrieval,
    run_model_once,
    run_with_timeout,
)
from generation_errors import hosted_user_reason
from page_copy import _CLIENT_COPY
from session_keys import (
    ASK_INFLIGHT,
    BM25_STATE,
    CHUNKS,
    DEVELOPER_MODE,
    DUMMY_GENERATOR_ONLY,
    ENABLE_RERANKER,
    LAST_ANSWER,
    LAST_CONTEXT,
    LAST_GENERATION_ERROR,
    LAST_QUERY,
    LAST_RAW_RESULTS,
    LAST_RETRIEVAL_METRICS,
    LAST_RETRIEVAL_MODE,
    LAST_RETRIEVED_DOCS,
    MESSAGES,
    QUEUED_QUESTION,
    RETRIEVAL_STRATEGY,
    USE_PAGE_SEPARATORS,
    VECTOR_STORE,
)
from session_upload import _chat_blocked_user_message, paint_status
from settings import DemoSettings
from sources_panel import (
    _build_sources_payload,
    _dev_panel_title,
    _question_preview,
    _remember_response_timing,
)
from usage_caps import ModelCallPermit, begin_model_call, visitor_key

logger = logging.getLogger(__name__)

DEFAULT_ASK_TIMEOUT_S = 90.0
MIN_ASK_TIMEOUT_S = 1.0
WORKING_TIMER_TICK_S = 0.12
WORKING_TIMER_JOIN_S = 5.0

RETRIEVAL_FAILED_REPLY = "I couldn't retrieve relevant document chunks right now. Please try again."
NO_ANSWER_FALLBACK = "I could not generate an answer at this time. Please try again."
GENERATION_FAILED_PREFIX = "I couldn't generate an answer right now."
EMPTY_QUESTION_REPLY = "Please enter a non-empty question."

# A look-up that raises one of these stores a retrieval failure instead of crashing.
_LOOKUP_ERRORS = (AskTimeoutError, AttributeError, KeyError, TypeError, ValueError, RuntimeError)

_PROVIDER_ERROR = {
    "anthropic": ("Anthropic", "ANTHROPIC_API_KEY"),
    "openai": ("OpenAI", "OPENAI_API_KEY"),
    "xai": ("xAI", "XAI_API_KEY"),
}
_HOSTED_TIMEOUT_STAGES = {
    "anthropic": ("anthropic_call_start", "anthropic_call_end", "anthropic_timeout"),
    "openai": ("openai_call_start", "openai_call_end", "openai_timeout"),
    "xai": ("xai_call_start", "xai_call_end", "xai_timeout"),
}

AskKey = tuple[str, str]
Ranked = list[tuple[Document, float]]


@dataclass(frozen=True)
class AskStart:
    """Which attempt this pass runs, and whether it resumes a stopped one."""

    question: str
    ask_key: AskKey
    generation: int
    resuming: bool


@dataclass(frozen=True)
class RetrievalInputs:
    """Session knobs read once at the start of a look-up."""

    strategy: str
    vector_store: Any
    chunks: list[Document]
    bm25_index: object | None
    bm25_warning: str | None
    candidate_limit: int
    enable_reranker: bool
    use_page_separators: bool


@dataclass(frozen=True)
class Retrieved:
    """Ranked chunks and the context built from them."""

    raw_results: Ranked = field(default_factory=list)
    mode: str | None = None
    warning: str | None = None
    diag: dict[str, int] = field(default_factory=dict)
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    retrieved_docs: list[Document] = field(default_factory=list)
    context: str = ""


@dataclass(frozen=True)
class Generated:
    """What the guard, cap, or model produced."""

    answer: str | None = None
    generation_ms: float = 0.0
    usage_blocked: bool = False
    error: BaseException | None = None


@dataclass(frozen=True)
class LookUp:
    """One finished look-up, successful or not."""

    retrieved: Retrieved
    generated: Generated
    retrieval_error: BaseException | None = None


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


class _RetrievalFailed(Exception):
    """Carries what retrieval had already learned when one of its steps failed."""

    def __init__(self, cause: BaseException, partial: Retrieved) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.partial = partial


def elapsed_ms(started: float) -> float:
    """Milliseconds since a perf_counter start time."""
    return (time.perf_counter() - started) * 1000.0


@st.cache_resource(show_spinner=False)
def _get_cross_encoder(model_name: str):
    """Cache cross-encoder reranker model."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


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


def _active_provider_for_errors() -> str:
    """Provider name used when mapping generation failures to user-facing copy."""
    return resolve_llm_provider_name(dummy_mode=st.session_state.get(DUMMY_GENERATOR_ONLY, True))


def _generation_failure_reason(exc: BaseException) -> tuple[str, str]:
    """Return (short_user_reason, normalized_error_text)."""
    error_text = str(exc).lower()
    provider = _active_provider_for_errors()

    known = _PROVIDER_ERROR.get(provider)
    if known:
        # Raw API text stays in the log. Chat and the banner get a short reason.
        label, key_env = known
        return hosted_user_reason(exc, label=label, key_env=key_env), error_text
    return "Could not generate an answer right now.", error_text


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


def _current_visitor_key() -> str:
    """Address from X-Forwarded-For, or this browser session when it is absent."""
    ctx = get_script_run_ctx()
    session_id = str(getattr(ctx, "session_id", "") or "")
    return visitor_key(st.context.headers, session_id)


def _model_attempt_id(ask_key: AskKey, generation: int) -> str:
    """One id per look-up attempt, so a rerun does not take a second slot."""
    session_id, question = ask_key
    return f"{session_id}:{generation}:{question}"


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


def _collect_generated_answer(
    *,
    context: str,
    query: str,
    dummy_mode: bool,
    stash_key: AskKey,
    generation: int,
    timeout_seconds: float,
) -> str:
    """Join token chunks on the worker. Stash the text before returning.

    The script thread may be stopped at the next session-state write, after
    this returns. The stash is what the following pass stores, so the model
    is not called again. Anthropic gets its own timeout log on this thread:
    a hung call logs ``anthropic_timeout`` even if the script is already gone.
    """
    provider = resolve_llm_provider_name(dummy_mode=dummy_mode)
    stages = _HOSTED_TIMEOUT_STAGES.get(provider)
    if api_base_url():
        text = chat_via_api(context=context, query=query, dummy_mode=dummy_mode)
    elif stages:
        start_stage, end_stage, timeout_stage = stages
        text = call_with_stage_timeout(
            lambda: "".join(
                rag.generate_answer_stream(context=context, query=query, dummy_mode=dummy_mode)
            ),
            timeout_seconds,
            question=query,
            start_stage=start_stage,
            end_stage=end_stage,
            timeout_stage=timeout_stage,
        )
    else:
        text = "".join(
            rag.generate_answer_stream(context=context, query=query, dummy_mode=dummy_mode)
        )
    answer = text if isinstance(text, str) else ""
    remember_answer(stash_key, generation, answer)
    return answer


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


def _retrieval_inputs(settings: DemoSettings) -> RetrievalInputs:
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
    )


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
        inputs = _retrieval_inputs(settings)
        dummy_mode = st.session_state[DUMMY_GENERATOR_ONLY]
        timeout_seconds = _ask_timeout_seconds()
        # Step 2: retrieve, or reuse what an interrupted pass already found.
        retrieved = _retrieve_or_resume(
            start,
            inputs=inputs,
            settings=settings,
            retrieval_start=retrieval_start,
            total_start=total_start,
            timeout_seconds=timeout_seconds,
        )
        # Step 3: context guard, usage cap, then the model.
        generated = _answer_from_context(
            start,
            retrieved=retrieved,
            settings=settings,
            dummy_mode=dummy_mode,
            total_start=total_start,
            timeout_seconds=timeout_seconds,
        )
    except _RetrievalFailed as failed:
        return _failed_look_up(start.question, failed.partial, failed.cause, retrieval_start)
    except _LOOKUP_ERRORS as exc:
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
    _publish_retrieval(question, failed)
    st.session_state[LAST_ANSWER] = None
    return LookUp(retrieved=failed, generated=Generated(), retrieval_error=exc)


def _publish_retrieval(question: str, retrieved: Retrieved) -> None:
    st.session_state[LAST_RETRIEVAL_MODE] = retrieved.mode
    st.session_state[LAST_RAW_RESULTS] = retrieved.raw_results
    st.session_state[LAST_QUERY] = question
    st.session_state[LAST_RETRIEVED_DOCS] = retrieved.retrieved_docs
    st.session_state[LAST_CONTEXT] = retrieved.context


def _retrieve_or_resume(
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
        _publish_retrieval(start.question, retrieved)
        return retrieved
    retrieved = _retrieve_fresh(
        start.question,
        inputs=inputs,
        settings=settings,
        retrieval_start=retrieval_start,
        total_start=total_start,
        timeout_seconds=timeout_seconds,
    )
    _publish_retrieval(start.question, retrieved)
    remember_retrieval(start.ask_key, start.generation, _saved_payload(retrieved))
    log_ask_stage(
        "retrieval_done",
        question=start.question,
        elapsed_ms=retrieved.retrieval_ms,
        chunks=len(retrieved.raw_results),
        mode=retrieved.mode,
    )
    return retrieved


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
    Downstream: a failing step raises ``_RetrievalFailed`` with what was already
    known, so the developer metrics still show the diag and warnings.
    """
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
    except _LOOKUP_ERRORS as exc:
        raise _RetrievalFailed(exc, partial) from exc


def _answer_from_context(
    start: AskStart,
    *,
    retrieved: Retrieved,
    settings: DemoSettings,
    dummy_mode: bool,
    total_start: float,
    timeout_seconds: float,
) -> Generated:
    """Pick who answers: the context guard, the usage cap, or the model.

    Story: a thin context is refused without a model call, a spent cap gets the
    cap text, and everything else goes to the model once.
    Steps: guard, cap, model.
    Downstream: ``Generated.answer`` is also in ``last_answer`` for the reply.
    """
    # Step 1: the context guard. The model is not called and no cap slot is used.
    context_ok, _context_gap = context_sufficient_for_query(start.question, retrieved.context)
    if settings.context_sufficiency_guard and not context_ok:
        return _skip_for_context_guard(start)
    # Step 2: the usage cap.
    permit = _model_call_permit(start)
    if permit is None or not permit.call_model:
        return _block_for_usage_cap(start, permit)
    # Step 3: the model, once per attempt.
    return _generate(
        start,
        context=retrieved.context,
        dummy_mode=dummy_mode,
        total_start=total_start,
        timeout_seconds=timeout_seconds,
        retrieval_ms=retrieved.retrieval_ms,
    )


def _skip_for_context_guard(start: AskStart) -> Generated:
    # The model is not called, so this question does not use a cap slot.
    begin_model_call(
        visitor_key=_current_visitor_key(),
        attempt_id=_model_attempt_id(start.ask_key, start.generation),
        guard_skipped=True,
        already_started=False,
    )
    remember_answer(start.ask_key, start.generation, INSUFFICIENT_CONTEXT_ANSWER)
    st.session_state[LAST_ANSWER] = INSUFFICIENT_CONTEXT_ANSWER
    st.session_state[LAST_GENERATION_ERROR] = None
    st.session_state[LAST_RETRIEVAL_MODE] = f"{st.session_state[LAST_RETRIEVAL_MODE]}_context_guard"
    return Generated(answer=INSUFFICIENT_CONTEXT_ANSWER)


def _model_call_permit(start: AskStart) -> ModelCallPermit | None:
    """None when the cap text is already stashed, or the cap store could not be read."""
    stashed_answer = peek_answer(start.ask_key)
    already_started = stashed_answer is not None or generation_pending(start.ask_key)
    if stashed_answer == _CLIENT_COPY["usage_cap"]:
        return None
    try:
        return begin_model_call(
            visitor_key=_current_visitor_key(),
            attempt_id=_model_attempt_id(start.ask_key, start.generation),
            guard_skipped=False,
            already_started=already_started,
        )
    except Exception:
        logger.exception("Could not check the demo question cap")
        return None


def _block_for_usage_cap(start: AskStart, permit: ModelCallPermit | None) -> Generated:
    cap_text = _CLIENT_COPY["usage_cap"]
    remember_answer(start.ask_key, start.generation, cap_text)
    st.session_state[LAST_ANSWER] = cap_text
    st.session_state[LAST_GENERATION_ERROR] = None
    log_ask_stage(
        "usage_cap",
        question=start.question,
        reason=(permit.blocked_reason if permit is not None and permit.blocked_reason else "cap"),
    )
    return Generated(answer=cap_text, usage_blocked=True)


def _generate(
    start: AskStart,
    *,
    context: str,
    dummy_mode: bool,
    total_start: float,
    timeout_seconds: float,
    retrieval_ms: float,
) -> Generated:
    """Call the model once for this attempt; a resumed pass reads the stash."""
    generation_start = time.perf_counter()
    model_timeout = remaining_timeout(total_start, timeout_seconds)
    answer: str | None = None
    generation_error: BaseException | None = None
    try:
        streamed = run_model_once(
            start.ask_key,
            lambda: _collect_generated_answer(
                context=context,
                query=start.question,
                dummy_mode=dummy_mode,
                stash_key=start.ask_key,
                generation=start.generation,
                timeout_seconds=model_timeout,
            ),
            model_timeout,
            question=start.question,
            resuming=start.resuming,
            retrieval_ms=retrieval_ms,
        )
        # End is logged inside run_model_once, before this write.
        # The write is a yield point: a pending Ask rerun raises
        # here and does not store the value.
        st.session_state[LAST_GENERATION_ERROR] = None
        st.session_state[LAST_ANSWER] = streamed
        answer = streamed
    except Exception as exc:
        generation_error = exc
        invalidate_answer(start.ask_key)
        st.session_state[LAST_ANSWER] = None
    generation_ms = elapsed_ms(generation_start)
    if generation_error is not None:
        log_ask_stage(
            "error",
            question=start.question,
            elapsed_ms=generation_ms,
            reason=type(generation_error).__name__,
        )
    return Generated(answer=answer, generation_ms=generation_ms, error=generation_error)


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
        reason, _ = _generation_failure_reason(exc)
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
