"""Generate step: write the answer from the retrieved pages.

Story: check the inputs, use the sample stub when it is on, otherwise stream
from the selected provider.
Steps: check the inputs, the sample stub, stream from the provider.
Downstream: the demo joins the chunks into the stored answer.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Iterator

from ai_doc.generate.checks import INSUFFICIENT_CONTEXT_ANSWER
from ai_doc.generate.providers import LLMProvider, get_llm_provider, resolve_llm_provider_name

# Verbatim sample-NDA lines used when DEMO_STUB_LLM is on (no API key).
_SAMPLE_TERM_LINE = (
    "This Agreement shall remain in effect for a period of three (3) years "
    "from the date of signing."
)
_SAMPLE_LAW_LINE = (
    "This Agreement shall be governed by the laws of Spain. "
    "Any dispute arising hereunder shall be resolved exclusively in the courts of Madrid."
)


def _env_flag(name: str) -> bool:
    return (os.getenv(name) or "").strip().lower() in {"1", "true", "yes", "on"}


def stub_demo_answer(query: str) -> str | None:
    """Canned sample-NDA answers for captures. None when the env flag is off."""
    if not _env_flag("DEMO_STUB_LLM"):
        return None
    lowered = (query or "").lower()
    # Test-only HTML escape probe (set DEMO_STUB_HTML_ANSWER=1 in browser tests).
    if _env_flag("DEMO_STUB_HTML_ANSWER"):
        return (
            "<img src=x onerror=alert(1)>\n\n<script>alert(1)</script> payload about Spain / Madrid"
        )
    if "penalty" in lowered or "fee" in lowered:
        return INSUFFICIENT_CONTEXT_ANSWER
    if "law" in lowered or "dispute" in lowered:
        return f"Spain / Madrid\n\n{_SAMPLE_LAW_LINE}"
    if "long" in lowered or "last" in lowered or "term" in lowered:
        return f"3 years\n\n{_SAMPLE_TERM_LINE}"
    return INSUFFICIENT_CONTEXT_ANSWER


def _stub_stream_delay_seconds() -> float:
    raw = (os.getenv("DEMO_STUB_STREAM_DELAY_MS") or "").strip()
    if not raw:
        return 0.0
    try:
        return max(0.0, float(raw) / 1000.0)
    except ValueError:
        return 0.0


def stub_demo_answer_stream(query: str) -> Iterator[str] | None:
    """Yield the canned answer in tokens, optionally pausing like a hosted model."""
    canned = stub_demo_answer(query)
    if canned is None:
        return None
    delay = _stub_stream_delay_seconds()
    tokens = canned.split(" ")

    def _chunks() -> Iterator[str]:
        for i, token in enumerate(tokens):
            yield token if i == len(tokens) - 1 else f"{token} "
            if delay:
                time.sleep(delay)

    return _chunks()


CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0B-\x1F\x7F]")


def _normalize_untrusted_text(text: str, max_chars: int) -> str:
    """Trim and sanitize untrusted user/document text for prompting."""
    cleaned = CONTROL_CHARS_RE.sub("", text or "").strip()
    if len(cleaned) > max_chars:
        return cleaned[:max_chars]
    return cleaned


def _prepare_generation_inputs(
    context: str,
    query: str,
) -> tuple[str, str] | str:
    """Validate/sanitize inputs. Return `(safe_context, safe_query)` or an error message."""
    safe_query = _normalize_untrusted_text(query, max_chars=2000)
    if not safe_query:
        return "Please enter a non-empty question."
    safe_context = _normalize_untrusted_text(context, max_chars=12000)
    if not safe_context:
        return INSUFFICIENT_CONTEXT_ANSWER
    return safe_context, safe_query


def _provider_for(dummy_mode: bool) -> LLMProvider:
    """The selected answer provider for this call."""
    provider_name = resolve_llm_provider_name(dummy_mode=dummy_mode)
    return get_llm_provider(provider_name)


def _stream_from_provider(context: str, query: str, dummy_mode: bool) -> Iterator[str]:
    """Stream from the selected provider, or yield one full chunk.

    Providers that support native streaming use `.stream()`. If streaming is
    missing, the full provider result is yielded as one chunk. A missing or
    bad key is not retried.
    """
    provider = _provider_for(dummy_mode)
    stream_fn = getattr(provider, "stream", None)
    if callable(stream_fn):
        yield from stream_fn(context, query)
        return
    answer = provider.generate(context, query)
    if answer:
        yield answer


def _generate_answer(context: str, query: str, dummy_mode: bool = True) -> str:
    """Write a full answer from retrieved context and the question.

    Story: check the inputs, then ask the stub or the provider for one string.
    Steps: check the inputs, the sample stub, the provider.
    Provider selection: explicit `LLM_PROVIDER` env wins (`anthropic`, `openai`,
    `xai`, or `dummy`). When unset, `dummy_mode` (and thus Streamlit's
    `USE_DUMMY_GENERATOR`) maps to dummy vs `generation.provider` in config.
    """
    # Step 1: check the inputs.
    prepared = _prepare_generation_inputs(context, query)
    if isinstance(prepared, str):
        return prepared
    safe_context, safe_query = prepared
    # Step 2: the sample stub, when it is on.
    canned = stub_demo_answer(safe_query)
    if canned is not None:
        return canned
    # Step 3: the selected provider writes the full answer.
    return _provider_for(dummy_mode).generate(safe_context, safe_query)


def generate(
    context: str,
    query: str,
    dummy_mode: bool = True,
) -> Iterator[str]:
    """Yield answer text chunks for progressive UI (`st.write_stream`).

    Story: check the inputs, then yield tokens from the stub or the provider.
    Steps: check the inputs, the sample stub, stream from the provider.
    Same provider selection and input validation as `_generate_answer`.
    """
    # Step 1: check the inputs.
    prepared = _prepare_generation_inputs(context, query)
    if isinstance(prepared, str):
        yield prepared
        return
    safe_context, safe_query = prepared
    # Step 2: the sample stub, when it is on.
    canned_stream = stub_demo_answer_stream(safe_query)
    if canned_stream is not None:
        yield from canned_stream
        return
    # Step 3: stream from the selected provider.
    yield from _stream_from_provider(safe_context, safe_query, dummy_mode)
