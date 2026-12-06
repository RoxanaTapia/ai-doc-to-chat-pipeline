"""Hosted answer models called through their own SDKs.

Story
-----
Issue #294 step 3: the official `anthropic` and `openai` SDKs replace
ChatAnthropic and ChatOpenAI. xAI stays on the OpenAI SDK with `XAI_BASE_URL`.
A plain string prompt is still one user message. Temperature, max tokens,
timeout, and retries stay what those LangChain clients sent.

Steps
-----
1. `_ChatCall` records the model, temperature, max tokens, and timeout
2. Each provider opens its SDK client and sends that one user message
3. `generate` returns stripped text; `stream` yields plain text chunks

Downstream
----------
`generate.py` calls `get_llm_provider`. The text splitter still uses LangChain.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import anthropic
import openai
from anthropic.types import Message, MessageParam, TextBlock
from openai.types.chat import ChatCompletion, ChatCompletionChunk, ChatCompletionMessageParam

from ai_doc.rag.config import (
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_PROMPT_TEMPLATE,
    DEFAULT_XAI_MODEL,
    PROMPTS_PATH,
    XAI_BASE_URL,
    load_generation_config,
    load_rag_prompt,
)

logger = logging.getLogger(__name__)

# `anthropic` 2.x defaults to API version 2026-10-21, which rejects `temperature`,
# `top_p`, and `top_k` on every model (400: "Extra inputs are not permitted").
# Haiku 4.5 still honors temperature on 2023-06-01, including 0 for do_sample=false.
_ANTHROPIC_SAMPLING_API_VERSION = "2023-06-01"

# ChatAnthropic set max_retries=2. ChatOpenAI left it unset, and the OpenAI
# SDK default is also 2. Pass 2 so a later SDK default cannot drift.
_HOSTED_MAX_RETRIES = 2

SUPPORTED_LLM_PROVIDERS = frozenset({"anthropic", "openai", "xai", "dummy"})
_PROVIDER_API_KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "xai": "XAI_API_KEY",
}
DUMMY_UI_RESPONSE = (
    "This is a UI demo — no AI model is running here.\n\n"
    "Upload and search work, but answers are not generated on this host.\n\n"
    "For real grounded answers on your documents, request access to the "
    "[live pilot](https://ai-doc-pilot.roxanatapia.dev)."
)


@runtime_checkable
class LLMProvider(Protocol):
    """Swappable generation backend used by `generate_answer` / `generate_answer_stream`."""

    def generate(self, context: str, query: str) -> str:
        """Return an answer string grounded in `context` for `query`."""
        ...

    def stream(self, context: str, query: str) -> Iterator[str]:
        """Yield answer text chunks for progressive UI (e.g. `st.write_stream`)."""
        ...


def _format_prompt(template: str, context: str, query: str) -> str:
    """Render prompt template while supporting `question` and legacy `query` keys."""
    try:
        # Provide both keys so mixed templates using {question} and {query} work.
        return template.format(context=context, question=query, query=query)
    except (KeyError, ValueError) as exc:
        logger.warning("Invalid prompt template; falling back to default template: %s", exc)
        return DEFAULT_PROMPT_TEMPLATE.format(context=context, question=query, query=query)


def _dummy_response() -> str:
    """Placeholder text for UI / test dummy mode (no hosted LLM)."""
    return DUMMY_UI_RESPONSE


def _prompt_for_generation(context: str, query: str) -> str:
    """Build the RAG prompt from YAML template (or default)."""
    prompt_template = load_rag_prompt() if PROMPTS_PATH.exists() else DEFAULT_PROMPT_TEMPLATE
    return _format_prompt(prompt_template, context=context, query=query)


def _as_float(value: object) -> float:
    """Read a generation number. Bool is rejected so True does not become 1.0."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"expected a number, got {type(value).__name__}")
    return float(value)


def _as_int(value: object) -> int:
    """Read a generation count. Bool is rejected so True does not become 1."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"expected an integer, got {type(value).__name__}")
    return int(value)


def _effective_temperature(settings: Mapping[str, object]) -> float:
    """0.0 when sampling is off, so answers stay deterministic."""
    if settings["do_sample"]:
        return _as_float(settings["temperature"])
    return 0.0


def _require_api_key(provider: str) -> str:
    """Return the selected provider's API key or raise a clear operator error."""
    env_name = _PROVIDER_API_KEYS[provider]
    key = (os.getenv(env_name) or "").strip()
    if not key:
        raise RuntimeError(
            f"{env_name} is not set. Add it to your local .env "
            f"(never commit the key). Required when LLM_PROVIDER={provider}."
        )
    return key


@dataclass(frozen=True, kw_only=True)
class _ChatCall:
    """The fields LangChain sent for one string prompt.

    Story
    -----
    ChatAnthropic and ChatOpenAI turned a plain string into a single user
    message and sent the model, temperature, and max tokens. Timeout and
    retries lived on the client. This record is that same call.

    Steps
    -----
    1. Read the model name for the selected provider
    2. Temperature is 0.0 when `do_sample` is off
    3. Max tokens and timeout come from generation settings

    Downstream
    ----------
    `_complete_anthropic`, `_stream_anthropic`, `_complete_openai`, and
    `_stream_openai`.
    """

    model: str
    temperature: float
    max_tokens: int
    timeout_seconds: float


def _chat_call(settings: Mapping[str, object], *, model_key: str, default_model: str) -> _ChatCall:
    """Build one hosted call from generation settings."""
    raw_model = settings.get(model_key)
    model = str(raw_model) if raw_model else default_model
    return _ChatCall(
        model=model,
        temperature=_effective_temperature(settings),
        max_tokens=_as_int(settings["max_new_tokens"]),
        timeout_seconds=_as_float(settings["timeout_seconds"]),
    )


def _user_messages(prompt: str) -> list[MessageParam]:
    """One user turn. LangChain wrapped a plain string prompt as a human message."""
    return [{"role": "user", "content": prompt}]


def _openai_messages(prompt: str) -> list[ChatCompletionMessageParam]:
    """Same user turn, typed for the OpenAI chat completions API."""
    return [{"role": "user", "content": prompt}]


def _anthropic_client(*, api_key: str, timeout_seconds: float) -> anthropic.Anthropic:
    """Open an Anthropic client with the sampling API version pinned.

    Story
    -----
    Haiku 4.5 accepts temperature on API version 2023-06-01 and rejects it on
    2026-10-21. The header is set here so a newer SDK default cannot 400 the
    request. Send temperature only, never top_p. Haiku 4.5 rejects both together.

    Steps
    -----
    1. Pass the key, the generation timeout, and two retries
    2. Pin `anthropic-version` in the SDK default headers

    Downstream
    ----------
    `_generate_with_anthropic` and `_stream_with_anthropic`.
    """
    # Step 1: Timeout matches the float LangChain stored on the client.
    # Step 2: Custom headers override the SDK's anthropic-version constant.
    return anthropic.Anthropic(
        api_key=api_key,
        timeout=timeout_seconds,
        max_retries=_HOSTED_MAX_RETRIES,
        default_headers={"anthropic-version": _ANTHROPIC_SAMPLING_API_VERSION},
    )


def _openai_client(
    *,
    api_key: str,
    timeout_seconds: float,
    base_url: str | None = None,
) -> openai.OpenAI:
    """Open an OpenAI client. xAI passes `base_url`; OpenAI leaves it to the SDK.

    Story
    -----
    ChatOpenAI put the timeout on the client and left retries at the SDK
    default of 2. xAI used the same client with `XAI_BASE_URL`.

    Steps
    -----
    1. Pass the key, timeout, and two retries
    2. Set `base_url` only for xAI

    Downstream
    ----------
    OpenAI and xAI generate and stream.
    """
    if base_url is None:
        return openai.OpenAI(
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=_HOSTED_MAX_RETRIES,
        )
    return openai.OpenAI(
        api_key=api_key,
        timeout=timeout_seconds,
        max_retries=_HOSTED_MAX_RETRIES,
        base_url=base_url,
    )


def _anthropic_answer_text(message: Message) -> str:
    """Join Anthropic text blocks and strip, as the old content normalizer did."""
    parts = [block.text for block in message.content if isinstance(block, TextBlock)]
    return "".join(parts).strip()


def _openai_answer_text(completion: ChatCompletion) -> str:
    """Return the first choice's text, stripped. Empty when the model sends none."""
    content = completion.choices[0].message.content
    return (content or "").strip()


def _openai_delta_text(chunk: ChatCompletionChunk) -> str:
    """Text in one stream chunk. Usage chunks have no choices."""
    if not chunk.choices:
        return ""
    return chunk.choices[0].delta.content or ""


def _complete_anthropic(client: anthropic.Anthropic, call: _ChatCall, prompt: str) -> str:
    """Send one Anthropic completion and return stripped text.

    `anthropic>=1` dropped `temperature` as a named argument. `extra_body` is
    merged into the JSON body, so the wire request still carries temperature.
    """
    # Step 1: One user message. Temperature rides in extra_body.
    message = client.messages.create(
        model=call.model,
        max_tokens=call.max_tokens,
        messages=_user_messages(prompt),
        extra_body={"temperature": call.temperature},
    )
    # Step 2: Join text blocks.
    return _anthropic_answer_text(message)


def _stream_anthropic(client: anthropic.Anthropic, call: _ChatCall, prompt: str) -> Iterator[str]:
    """Yield non-empty Anthropic text deltas. Empty deltas are skipped."""
    with client.messages.stream(
        model=call.model,
        max_tokens=call.max_tokens,
        messages=_user_messages(prompt),
        extra_body={"temperature": call.temperature},
    ) as stream:
        for text in stream.text_stream:
            if text:
                yield text


def _complete_openai(client: openai.OpenAI, call: _ChatCall, prompt: str) -> str:
    """Send one chat completion and return stripped text."""
    completion = client.chat.completions.create(
        model=call.model,
        temperature=call.temperature,
        max_tokens=call.max_tokens,
        messages=_openai_messages(prompt),
    )
    return _openai_answer_text(completion)


def _stream_openai(client: openai.OpenAI, call: _ChatCall, prompt: str) -> Iterator[str]:
    """Yield non-empty OpenAI text deltas. Empty deltas are skipped."""
    chunks = client.chat.completions.create(
        model=call.model,
        temperature=call.temperature,
        max_tokens=call.max_tokens,
        messages=_openai_messages(prompt),
        stream=True,
    )
    # Step 1: Yield non-empty deltas. Step 2: Close the stream, including
    #         when the caller stops early. LangChain did this with `with`.
    try:
        for chunk in chunks:
            text = _openai_delta_text(chunk)
            if text:
                yield text
    finally:
        chunks.close()


def _settings_or_loaded(settings: dict[str, Any] | None) -> dict[str, Any]:
    if settings is None:
        return load_generation_config()
    return settings


def _generate_with_anthropic(
    context: str,
    query: str,
    settings: dict[str, Any] | None = None,
) -> str:
    """Generate answer text with the Anthropic SDK.

    Story
    -----
    Same call ChatAnthropic made: one user message, temperature only, the
    pinned API version on the client.

    Steps
    -----
    1. Require the API key before any client is built
    2. Open the client and send the RAG prompt
    3. Return stripped text

    Downstream
    ----------
    `AnthropicLLMProvider.generate`.
    """
    # Step 1: A missing key raises before the SDK client exists.
    api_key = _require_api_key("anthropic")
    resolved = _settings_or_loaded(settings)
    call = _chat_call(resolved, model_key="anthropic_model", default_model=DEFAULT_ANTHROPIC_MODEL)
    # Step 2: Send the same prompt string the LangChain path sent.
    client = _anthropic_client(api_key=api_key, timeout_seconds=call.timeout_seconds)
    prompt = _prompt_for_generation(context, query)
    return _complete_anthropic(client, call, prompt)


def _generate_with_openai(
    context: str,
    query: str,
    settings: dict[str, Any] | None = None,
) -> str:
    """Generate answer text with the OpenAI SDK.

    Story
    -----
    Same call ChatOpenAI made: one user message and temperature only.

    Steps
    -----
    1. Require the API key before any client is built
    2. Open the client and send the RAG prompt
    3. Return stripped text

    Downstream
    ----------
    `OpenAILLMProvider.generate`.
    """
    api_key = _require_api_key("openai")
    resolved = _settings_or_loaded(settings)
    call = _chat_call(resolved, model_key="openai_model", default_model=DEFAULT_OPENAI_MODEL)
    client = _openai_client(api_key=api_key, timeout_seconds=call.timeout_seconds)
    prompt = _prompt_for_generation(context, query)
    return _complete_openai(client, call, prompt)


def _generate_with_xai(
    context: str,
    query: str,
    settings: dict[str, Any] | None = None,
) -> str:
    """Generate answer text with xAI through the OpenAI SDK.

    Story
    -----
    Same call as OpenAI, with `base_url` set to `XAI_BASE_URL`.

    Steps
    -----
    1. Require the API key before any client is built
    2. Open the client on the xAI endpoint and send the RAG prompt
    3. Return stripped text

    Downstream
    ----------
    `XAILLMProvider.generate`.
    """
    api_key = _require_api_key("xai")
    resolved = _settings_or_loaded(settings)
    call = _chat_call(resolved, model_key="xai_model", default_model=DEFAULT_XAI_MODEL)
    client = _openai_client(
        api_key=api_key,
        timeout_seconds=call.timeout_seconds,
        base_url=XAI_BASE_URL,
    )
    prompt = _prompt_for_generation(context, query)
    return _complete_openai(client, call, prompt)


def _stream_with_anthropic(
    context: str,
    query: str,
    settings: dict[str, Any] | None = None,
) -> Iterator[str]:
    """Stream plain text chunks from the Anthropic SDK.

    Story
    -----
    Each yielded string is one non-empty text delta, the same pieces the
    LangChain stream path surfaced after content normalization.

    Steps
    -----
    1. Require the API key before any client is built
    2. Stream the RAG prompt
    3. Yield each non-empty text delta

    Downstream
    ----------
    `AnthropicLLMProvider.stream`.
    """
    api_key = _require_api_key("anthropic")
    resolved = _settings_or_loaded(settings)
    call = _chat_call(resolved, model_key="anthropic_model", default_model=DEFAULT_ANTHROPIC_MODEL)
    client = _anthropic_client(api_key=api_key, timeout_seconds=call.timeout_seconds)
    prompt = _prompt_for_generation(context, query)
    yield from _stream_anthropic(client, call, prompt)


def _stream_with_openai(
    context: str,
    query: str,
    settings: dict[str, Any] | None = None,
) -> Iterator[str]:
    """Stream plain text chunks from the OpenAI SDK.

    Story
    -----
    Each yielded string is one non-empty delta, matching the old stream path.

    Steps
    -----
    1. Require the API key before any client is built
    2. Stream the RAG prompt
    3. Yield each non-empty text delta

    Downstream
    ----------
    `OpenAILLMProvider.stream`.
    """
    api_key = _require_api_key("openai")
    resolved = _settings_or_loaded(settings)
    call = _chat_call(resolved, model_key="openai_model", default_model=DEFAULT_OPENAI_MODEL)
    client = _openai_client(api_key=api_key, timeout_seconds=call.timeout_seconds)
    prompt = _prompt_for_generation(context, query)
    yield from _stream_openai(client, call, prompt)


def _stream_with_xai(
    context: str,
    query: str,
    settings: dict[str, Any] | None = None,
) -> Iterator[str]:
    """Stream plain text chunks from xAI through the OpenAI SDK.

    Story
    -----
    Same stream as OpenAI, with `base_url` set to `XAI_BASE_URL`.

    Steps
    -----
    1. Require the API key before any client is built
    2. Stream the RAG prompt on the xAI endpoint
    3. Yield each non-empty text delta

    Downstream
    ----------
    `XAILLMProvider.stream`.
    """
    api_key = _require_api_key("xai")
    resolved = _settings_or_loaded(settings)
    call = _chat_call(resolved, model_key="xai_model", default_model=DEFAULT_XAI_MODEL)
    client = _openai_client(
        api_key=api_key,
        timeout_seconds=call.timeout_seconds,
        base_url=XAI_BASE_URL,
    )
    prompt = _prompt_for_generation(context, query)
    yield from _stream_openai(client, call, prompt)


def _stream_with_generate_fallback(
    stream_fn,
    generate_fn,
    *,
    label: str,
) -> Iterator[str]:
    """Yield from `stream_fn`; if stream fails before any chunk, yield `generate_fn()` once."""
    yielded_any = False
    try:
        for chunk in stream_fn():
            yielded_any = True
            yield chunk
    except Exception as exc:
        if yielded_any:
            logger.exception("%s streaming interrupted after partial output: %s", label, exc)
            raise
        logger.warning("%s streaming failed; falling back to generate(): %s", label, exc)
        answer = generate_fn()
        if answer:
            yield answer


class DummyLLMProvider:
    """UI-demo generator: fixed placeholder, no model calls."""

    def generate(self, context: str, query: str) -> str:
        return _dummy_response()

    def stream(self, context: str, query: str) -> Iterator[str]:
        yield _dummy_response()


class _HostedLLMProvider:
    """Hosted generator. A missing API key raises before any request is sent."""

    label = "Hosted"
    key_env = ""

    def __init__(self, settings: dict[str, Any] | None = None) -> None:
        self._settings = settings

    def _generate_fn(self, context: str, query: str, settings: dict[str, Any] | None) -> str:
        raise NotImplementedError

    def _stream_fn(
        self, context: str, query: str, settings: dict[str, Any] | None
    ) -> Iterator[str]:
        raise NotImplementedError

    def generate(self, context: str, query: str) -> str:
        settings = self._settings if self._settings is not None else load_generation_config()
        try:
            return self._generate_fn(context, query, settings)
        except Exception as exc:
            if isinstance(exc, RuntimeError) and self.key_env in str(exc):
                raise
            logger.exception("%s generation failed: %s", self.label, exc)
            raise RuntimeError(f"{self.label} generation unavailable: {exc}") from exc

    def stream(self, context: str, query: str) -> Iterator[str]:
        settings = self._settings if self._settings is not None else load_generation_config()
        yield from _stream_with_generate_fallback(
            lambda: self._stream_fn(context, query, settings),
            lambda: self.generate(context, query),
            label=self.label,
        )


class AnthropicLLMProvider(_HostedLLMProvider):
    """Anthropic Claude generator (Haiku default)."""

    label = "Anthropic"
    key_env = "ANTHROPIC_API_KEY"

    def _generate_fn(self, context: str, query: str, settings: dict[str, Any] | None) -> str:
        return _generate_with_anthropic(context=context, query=query, settings=settings)

    def _stream_fn(
        self, context: str, query: str, settings: dict[str, Any] | None
    ) -> Iterator[str]:
        return _stream_with_anthropic(context=context, query=query, settings=settings)


class OpenAILLMProvider(_HostedLLMProvider):
    """OpenAI generator (GPT-4.1 mini default)."""

    label = "OpenAI"
    key_env = "OPENAI_API_KEY"

    def _generate_fn(self, context: str, query: str, settings: dict[str, Any] | None) -> str:
        return _generate_with_openai(context=context, query=query, settings=settings)

    def _stream_fn(
        self, context: str, query: str, settings: dict[str, Any] | None
    ) -> Iterator[str]:
        return _stream_with_openai(context=context, query=query, settings=settings)


class XAILLMProvider(_HostedLLMProvider):
    """xAI Grok generator."""

    label = "xAI"
    key_env = "XAI_API_KEY"

    def _generate_fn(self, context: str, query: str, settings: dict[str, Any] | None) -> str:
        return _generate_with_xai(context=context, query=query, settings=settings)

    def _stream_fn(
        self, context: str, query: str, settings: dict[str, Any] | None
    ) -> Iterator[str]:
        return _stream_with_xai(context=context, query=query, settings=settings)


def resolve_llm_provider_name(dummy_mode: bool = True) -> str:
    """Pick provider name from env, else map dummy mode to dummy vs the default.

    Resolution:
    1. `LLM_PROVIDER` env (non-empty) wins: anthropic, openai, xai, or dummy
    2. Else `dummy` when `dummy_mode` is set, otherwise `anthropic`
    """
    raw = os.getenv("LLM_PROVIDER")
    if raw is not None and (normalized := raw.strip()):
        return normalized.lower()
    if dummy_mode:
        return "dummy"
    return DEFAULT_LLM_PROVIDER


def get_llm_provider(
    name: str,
    settings: dict[str, Any] | None = None,
) -> LLMProvider:
    """Factory for generation backends selected by `LLM_PROVIDER` / resolve helpers."""
    normalized = (name or "").strip().lower()
    if normalized == "dummy":
        return DummyLLMProvider()
    factories = {
        "anthropic": AnthropicLLMProvider,
        "openai": OpenAILLMProvider,
        "xai": XAILLMProvider,
    }
    factory = factories.get(normalized)
    if factory is None:
        raise ValueError(
            f"Unknown LLM provider {normalized!r}. "
            f"Expected one of: {', '.join(sorted(SUPPORTED_LLM_PROVIDERS))}."
        )
    return factory(settings=settings)
