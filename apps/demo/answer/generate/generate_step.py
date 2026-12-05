"""Phase D, generate: answer from the retrieved context: guard, usage cap, then the model."""

from __future__ import annotations

import logging
import time

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

import ai_doc.rag as rag
from ai_doc.rag import resolve_llm_provider_name
from ai_doc.rag.citations import (
    INSUFFICIENT_CONTEXT_ANSWER,
    context_sufficient_for_query,
)
from answer.generate.errors import hosted_user_reason
from answer.generate.usage_caps import ModelCallPermit, begin_model_call, visitor_key
from setup.session_keys import (
    DUMMY_GENERATOR_ONLY,
    LAST_ANSWER,
    LAST_GENERATION_ERROR,
    LAST_RETRIEVAL_MODE,
)
from setup.settings import DemoSettings
from shared.api_client import api_base_url, chat_via_api
from shared.models import AskKey, AskStart, Generated, Retrieved, elapsed_ms
from shared.page_copy import _CLIENT_COPY
from shared.runtime import (
    call_with_stage_timeout,
    generation_pending,
    invalidate_answer,
    log_ask_stage,
    peek_answer,
    remaining_timeout,
    remember_answer,
    run_model_once,
)

logger = logging.getLogger(__name__)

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


def answer_from_context(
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


def _current_visitor_key() -> str:
    """Address from X-Forwarded-For, or this browser session when it is absent."""
    ctx = get_script_run_ctx()
    session_id = str(getattr(ctx, "session_id", "") or "")
    return visitor_key(st.context.headers, session_id)


def _model_attempt_id(ask_key: AskKey, generation: int) -> str:
    """One id per look-up attempt, so a rerun does not take a second slot."""
    session_id, question = ask_key
    return f"{session_id}:{generation}:{question}"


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


def generation_failure_reason(exc: BaseException) -> tuple[str, str]:
    """Return (short_user_reason, normalized_error_text)."""
    error_text = str(exc).lower()
    provider = active_provider_for_errors()

    known = _PROVIDER_ERROR.get(provider)
    if known:
        # Raw API text stays in the log. Chat and the banner get a short reason.
        label, key_env = known
        return hosted_user_reason(exc, label=label, key_env=key_env), error_text
    return "Could not generate an answer right now.", error_text


def active_provider_for_errors() -> str:
    """Provider name used when mapping generation failures to user-facing copy."""
    return resolve_llm_provider_name(dummy_mode=st.session_state.get(DUMMY_GENERATOR_ONLY, True))
