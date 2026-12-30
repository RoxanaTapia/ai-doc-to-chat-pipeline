"""OpenAI chat answers, one user message, with temperature."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import openai
from openai.types.chat import ChatCompletion, ChatCompletionChunk, ChatCompletionMessageParam

from ai_doc.answer.providers.api_key import require_api_key
from ai_doc.answer.providers.call_settings import ChatCall, chat_call, settings_or_loaded
from ai_doc.answer.providers.hosted import HOSTED_MAX_RETRIES, HostedLLMProvider
from ai_doc.answer.providers.prompt import prompt_for_generation
from ai_doc.generation_settings import DEFAULT_OPENAI_MODEL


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
    api_key = require_api_key("openai")
    resolved = settings_or_loaded(settings)
    call = chat_call(resolved, model_key="openai_model", default_model=DEFAULT_OPENAI_MODEL)
    client = openai_client(api_key=api_key, timeout_seconds=call.timeout_seconds)
    prompt = prompt_for_generation(context, query)
    return complete_openai(client, call, prompt)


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
    api_key = require_api_key("openai")
    resolved = settings_or_loaded(settings)
    call = chat_call(resolved, model_key="openai_model", default_model=DEFAULT_OPENAI_MODEL)
    client = openai_client(api_key=api_key, timeout_seconds=call.timeout_seconds)
    prompt = prompt_for_generation(context, query)
    yield from stream_openai(client, call, prompt)


class OpenAILLMProvider(HostedLLMProvider):
    """OpenAI generator (GPT-4.1 mini default)."""

    label = "OpenAI"
    key_env = "OPENAI_API_KEY"

    def _generate_fn(self, context: str, query: str, settings: dict[str, Any] | None) -> str:
        return _generate_with_openai(context=context, query=query, settings=settings)

    def _stream_fn(
        self, context: str, query: str, settings: dict[str, Any] | None
    ) -> Iterator[str]:
        return _stream_with_openai(context=context, query=query, settings=settings)
