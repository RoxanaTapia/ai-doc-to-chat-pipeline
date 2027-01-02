"""Question, generate: visitor-facing copy for generation failures.

Provider exceptions stay in the log. Chat and the error banner never repeat
the raw API body.
"""

from __future__ import annotations

import logging

import streamlit as st

from ai_doc.generate.providers import resolve_llm_provider_name
from setup.session import DUMMY_GENERATOR_ONLY

logger = logging.getLogger(__name__)

_PROVIDER_ERROR = {
    "anthropic": ("Anthropic", "ANTHROPIC_API_KEY"),
    "openai": ("OpenAI", "OPENAI_API_KEY"),
    "xai": ("xAI", "XAI_API_KEY"),
}


def hosted_user_reason(exc: BaseException, *, label: str, key_env: str) -> str:
    """Map a hosted-model failure to a short sentence safe to show in the demo."""
    logger.warning("%s answer failed: %s", label, exc)
    error_text = str(exc).lower()
    if (
        "api_key" in error_text
        or key_env.lower() in error_text
        or "authentication" in error_text
        or "401" in error_text
    ):
        return f"{label} rejected the API key. Check `{key_env}` in `.env`."
    if "rate" in error_text or "429" in error_text:
        return f"{label} rate limit reached. Wait a moment, then retry."
    if "timeout" in error_text or "timed out" in error_text:
        return f"{label} timed out. Retry with a shorter question."
    if "temperature" in error_text or "top_p" in error_text or "top_k" in error_text:
        return "The answer service could not use these settings. Please try again."
    return f"Could not generate an {label} answer right now."


def anthropic_user_reason(exc: BaseException) -> str:
    """Map an Anthropic failure to a short sentence safe to show in the demo."""
    return hosted_user_reason(exc, label="Anthropic", key_env="ANTHROPIC_API_KEY")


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
