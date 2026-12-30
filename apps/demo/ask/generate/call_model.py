"""Ask, generate: answer from the retrieved context: guard, usage cap, then the model."""

from __future__ import annotations

import logging
import time

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from ai_doc.answer import generate as answer_generate
from ai_doc.answer.checks import (
    INSUFFICIENT_CONTEXT_ANSWER,
    context_sufficient_for_query,
)
from ai_doc.answer.providers import resolve_llm_provider_name
from ask.answer_once import (
    attempt_log_id,
    generation_pending,
    invalidate_answer,
    peek_answer,
    remember_answer,
    run_model_once,
)
from ask.models import AskKey, AskStart, Generated, LookUpClock, Retrieved, elapsed_ms
from ask.stage_log import call_with_stage_timeout, log_ask_stage
from ask.timeout import remaining_timeout
from setup.session import (
    DUMMY_GENERATOR_ONLY,
    LAST_GENERATION_ERROR,
    LAST_RETRIEVAL_MODE,
)
from setup.settings import DemoSettings
from tour.copy.sentences import CLIENT_COPY

from .placeholder import shape_placeholder_answer
from .usage_caps import ModelCallPermit, begin_model_call, visitor_key

logger = logging.getLogger(__name__)

_HOSTED_TIMEOUT_STAGES = {
    "anthropic": ("anthropic_call_start", "anthropic_call_end", "anthropic_timeout"),
    "openai": ("openai_call_start", "openai_call_end", "openai_timeout"),
    "xai": ("xai_call_start", "xai_call_end", "xai_timeout"),
}
_CONTEXT_GUARD_SUFFIX = "_context_guard"


def generate_answer(
    attempt: AskStart,
    *,
    retrieved: Retrieved,
    settings: DemoSettings,
    clock: LookUpClock,
) -> Generated:
    """Write the answer from the retrieved chunks: guard, usage cap, then the model.

    Story: a thin context is refused without a model call, a spent cap gets the
    cap text, and everything else goes to the model once.
    Steps: guard, cap, model.
    Downstream: ``Generated.answer`` is what the reply stores.
    """
    dummy_mode = bool(st.session_state[DUMMY_GENERATOR_ONLY])
    # Step 1: the context guard. The model is not called and no cap slot is used.
    context_ok, _context_gap = context_sufficient_for_query(attempt.question, retrieved.context)
    if settings.search.context_guard and not context_ok:
        skipped = _skip_for_context_guard(attempt)
        if skipped is None:
            return _block_for_store_failure(attempt)
        return skipped
    # Step 2: the usage cap.
    permit = _model_call_permit(attempt)
    if permit is None:
        return _block_for_store_failure(attempt)
    if not permit.call_model:
        return _block_for_usage_cap(attempt, permit)
    # Step 3: the model, once per attempt.
    return _call_model_once(
        attempt,
        context=retrieved.context,
        dummy_mode=dummy_mode,
        clock=clock,
        retrieval_ms=retrieved.retrieval_ms,
    )


def _skip_for_context_guard(start: AskStart) -> Generated | None:
    """Refuse a thin context without calling the model or using a cap slot.

    None when the usage store could not be read. The caller then fails closed
    with the try-again line, not the usage-cap line.
    """
    # Step 1: record the skip so a rerun does not treat this as a model call.
    try:
        begin_model_call(
            visitor_key=_current_visitor_key(),
            attempt_id=_model_attempt_id(start.ask_key, start.generation),
            guard_skipped=True,
            already_started=False,
        )
    except Exception:
        logger.exception("Could not record the demo context skip")
        return None
    # Step 2: stash the refusal so a stopped pass can store it without a second guard.
    remember_answer(start.ask_key, start.generation, INSUFFICIENT_CONTEXT_ANSWER)
    st.session_state[LAST_GENERATION_ERROR] = None
    st.session_state[LAST_RETRIEVAL_MODE] = (
        f"{st.session_state[LAST_RETRIEVAL_MODE]}{_CONTEXT_GUARD_SUFFIX}"
    )
    return Generated(answer=INSUFFICIENT_CONTEXT_ANSWER)


def _model_call_permit(start: AskStart) -> ModelCallPermit | None:
    """None when the cap store could not be read.

    Story: a resume must not take a second slot, and a spent cap stays spent.
    Steps: read the stash, then ask the store for a permit.
    """
    # Step 1: a stashed answer or an in-flight call already started this attempt.
    stashed_answer = peek_answer(start.ask_key)
    already_started = stashed_answer is not None or generation_pending(start.ask_key)
    if stashed_answer == CLIENT_COPY["usage_cap"]:
        return ModelCallPermit(call_model=False, counted=False, blocked_reason="cap")
    if stashed_answer == CLIENT_COPY["usage_store_failed"]:
        return None
    # Step 2: reserve a slot, or fail closed if the store cannot be read.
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


def _current_visitor_key() -> str:
    """Address from X-Forwarded-For, or this browser session when it is absent."""
    ctx = get_script_run_ctx()
    session_id = str(getattr(ctx, "session_id", "") or "")
    return visitor_key(st.context.headers, session_id)


def _model_attempt_id(ask_key: AskKey, generation: int) -> str:
    """One id per look-up attempt, so a rerun does not take a second slot."""
    session_id, question = ask_key
    return f"{session_id}:{generation}:{question}"


def _block_for_usage_cap(start: AskStart, permit: ModelCallPermit) -> Generated:
    """The cap is spent. Stash the cap text and log the reason."""
    cap_text = CLIENT_COPY["usage_cap"]
    remember_answer(start.ask_key, start.generation, cap_text)
    st.session_state[LAST_GENERATION_ERROR] = None
    log_ask_stage(
        "usage_cap",
        attempt=start.log_id,
        reason=(permit.blocked_reason if permit.blocked_reason else "cap"),
    )
    return Generated(answer=cap_text, usage_blocked=True)


def _block_for_store_failure(start: AskStart) -> Generated:
    """The usage store failed. Fail closed with a try-again line, not the cap text."""
    text = CLIENT_COPY["usage_store_failed"]
    remember_answer(start.ask_key, start.generation, text)
    st.session_state[LAST_GENERATION_ERROR] = None
    log_ask_stage(
        "usage_store",
        attempt=start.log_id,
        reason="store",
    )
    return Generated(answer=text, usage_blocked=True)


def _call_model_once(
    start: AskStart,
    *,
    context: str,
    dummy_mode: bool,
    clock: LookUpClock,
    retrieval_ms: float,
) -> Generated:
    """Call the model once for this attempt; a resumed pass reads the stash.

    Story: the worker writes the answer, then this pass stores it.
    Steps: call once, write the session error slot, or invalidate on failure.
    """
    generation_start = time.perf_counter()
    model_timeout = remaining_timeout(clock.total_start, clock.timeout_s)
    answer: str | None = None
    generation_error: BaseException | None = None
    try:
        # Step 1: one model call, or the stash a stopped pass left.
        streamed = _model_text(
            start,
            context=context,
            dummy_mode=dummy_mode,
            model_timeout=model_timeout,
            retrieval_ms=retrieval_ms,
        )
        # End is logged inside run_model_once, before this write.
        # The write is a yield point: a pending Ask rerun raises
        # here and does not store the value.
        # Step 2: the session write a rerun can interrupt.
        st.session_state[LAST_GENERATION_ERROR] = None
        answer = streamed
    except Exception as exc:
        generation_error = exc
        invalidate_answer(start.ask_key)
    generation_ms = elapsed_ms(generation_start)
    if generation_error is not None:
        log_ask_stage(
            "error",
            attempt=start.log_id,
            elapsed_ms=generation_ms,
            reason=type(generation_error).__name__,
        )
    return Generated(answer=answer, generation_ms=generation_ms, error=generation_error)


def _model_text(
    start: AskStart,
    *,
    context: str,
    dummy_mode: bool,
    model_timeout: float,
    retrieval_ms: float,
) -> str:
    """The model text for this attempt: one call, or the stash a stopped pass left."""
    return run_model_once(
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
    is not called again. A hosted provider gets its own timeout log on this
    thread: a hung call logs the timeout stage even if the script is already gone.

    Story: the worker finishes the answer even if the script is gone.
    Steps: stream the model, shape a sample answer, stash the text.
    """
    provider = resolve_llm_provider_name(dummy_mode=dummy_mode)
    stages = _HOSTED_TIMEOUT_STAGES.get(provider)
    # Step 1: stream the model, with a timeout log when the provider is hosted.
    if stages:
        start_stage, end_stage, timeout_stage = stages
        text = call_with_stage_timeout(
            lambda: "".join(
                answer_generate.generate_answer_stream(
                    context=context, query=query, dummy_mode=dummy_mode
                )
            ),
            timeout_seconds,
            attempt=attempt_log_id(stash_key),
            start_stage=start_stage,
            end_stage=end_stage,
            timeout_stage=timeout_stage,
        )
    else:
        text = "".join(
            answer_generate.generate_answer_stream(
                context=context, query=query, dummy_mode=dummy_mode
            )
        )
    # Step 2: shape a sample answer, then stash before the script can stop.
    answer = shape_placeholder_answer(text if isinstance(text, str) else "")
    remember_answer(stash_key, generation, answer)
    return answer
