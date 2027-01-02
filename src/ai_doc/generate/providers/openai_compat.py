"""OpenAI-compatible chat: one implementation for OpenAI and xAI.

Story: both providers send the same user message through the OpenAI SDK.
Steps: take the provider settings, require that provider's key, then generate or stream.
Downstream: openai.py and xai.py pass their own settings into these helpers.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import openai
from openai.types.chat import ChatCompletion, ChatCompletionChunk, ChatCompletionMessageParam

from ai_doc.generate.providers.api_key import require_api_key
from ai_doc.generate.providers.call_settings import ChatCall, chat_call, settings_or_loaded
from ai_doc.generate.providers.hosted import HOSTED_MAX_RETRIES
from ai_doc.generate.providers.prompt import prompt_for_generation
from ai_doc.generation_settings import DEFAULT_OPENAI_MODEL, DEFAULT_XAI_MODEL, XAI_BASE_URL


@dataclass(frozen=True, kw_only=True)
class OpenAICompatSettings:
    """Provider name, key, model, and optional base URL for one OpenAI-compatible backend."""

    provider: str
    model_key: str
    default_model: str
    base_url: str | None = None


OPENAI_PROVIDER = OpenAICompatSettings(
    provider="openai",
    model_key="openai_model",
    default_model=DEFAULT_OPENAI_MODEL,
)
XAI_PROVIDER = OpenAICompatSettings(
    provider="xai",
    model_key="xai_model",
    default_model=DEFAULT_XAI_MODEL,
    base_url=XAI_BASE_URL,
)


def _openai_messages(prompt: str) -> list[ChatCompletionMessageParam]:
    """Same user turn, typed for the OpenAI chat completions API."""
    return [{"role": "user", "content": prompt}]


def openai_client(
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
            max_retries=HOSTED_MAX_RETRIES,
        )
    return openai.OpenAI(
        api_key=api_key,
        timeout=timeout_seconds,
        max_retries=HOSTED_MAX_RETRIES,
        base_url=base_url,
    )


def _openai_answer_text(completion: ChatCompletion) -> str:
    """Return the first choice's text, stripped. Empty when the model sends none."""
    content = completion.choices[0].message.content
    return (content or "").strip()


def _openai_delta_text(chunk: ChatCompletionChunk) -> str:
    """Text in one stream chunk. Usage chunks have no choices."""
    if not chunk.choices:
        return ""
    return chunk.choices[0].delta.content or ""


def complete_openai(client: openai.OpenAI, call: ChatCall, prompt: str) -> str:
    """Send one chat completion and return stripped text."""
    completion = client.chat.completions.create(
        model=call.model,
        temperature=call.temperature,
        max_tokens=call.max_tokens,
        messages=_openai_messages(prompt),
    )
    return _openai_answer_text(completion)


def stream_openai(client: openai.OpenAI, call: ChatCall, prompt: str) -> Iterator[str]:
    """Yield non-empty OpenAI text deltas. Empty deltas are skipped."""
    chunks = client.chat.completions.create(
        model=call.model,
        temperature=call.temperature,
        max_tokens=call.max_tokens,
        messages=_openai_messages(prompt),
        stream=True,
    )
    # Step 1: Yield non-empty deltas. Step 2: Close the stream, including
    #         when the caller stops early.
    try:
        for chunk in chunks:
            text = _openai_delta_text(chunk)
            if text:
                yield text
    finally:
        chunks.close()


def generate_with_openai_compat(
    context: str,
    query: str,
    settings: dict[str, Any] | None,
    provider: OpenAICompatSettings,
) -> str:
    """Generate answer text with the OpenAI SDK using this provider's settings."""
    api_key = require_api_key(provider.provider)
    resolved = settings_or_loaded(settings)
    call = chat_call(resolved, model_key=provider.model_key, default_model=provider.default_model)
    client = openai_client(
        api_key=api_key,
        timeout_seconds=call.timeout_seconds,
        base_url=provider.base_url,
    )
    prompt = prompt_for_generation(context, query)
    return complete_openai(client, call, prompt)


def stream_with_openai_compat(
    context: str,
    query: str,
    settings: dict[str, Any] | None,
    provider: OpenAICompatSettings,
) -> Iterator[str]:
    """Stream plain text chunks with the OpenAI SDK using this provider's settings."""
    api_key = require_api_key(provider.provider)
    resolved = settings_or_loaded(settings)
    call = chat_call(resolved, model_key=provider.model_key, default_model=provider.default_model)
    client = openai_client(
        api_key=api_key,
        timeout_seconds=call.timeout_seconds,
        base_url=provider.base_url,
    )
    prompt = prompt_for_generation(context, query)
    yield from stream_openai(client, call, prompt)
