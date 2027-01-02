"""Anthropic answers on the SDK default API version, without temperature."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import anthropic
from anthropic.types import Message, MessageParam, TextBlock

from ai_doc.generate.providers.api_key import require_api_key
from ai_doc.generate.providers.call_settings import ChatCall, chat_call, settings_or_loaded
from ai_doc.generate.providers.hosted import HOSTED_MAX_RETRIES, HostedLLMProvider
from ai_doc.generate.providers.prompt import prompt_for_generation
from ai_doc.generation_settings import DEFAULT_ANTHROPIC_MODEL


def _user_messages(prompt: str) -> list[MessageParam]:
    """One user turn. A plain string prompt is a single user message."""
    return [{"role": "user", "content": prompt}]


def _anthropic_client(*, api_key: str, timeout_seconds: float) -> anthropic.Anthropic:
    """Open an Anthropic client on the SDK's default API version.

    Story
    -----
    Anthropic answers stay grounded through the prompt, the citations, and
    the not-in-document check. Temperature is not part of that call, so the
    client leaves the API version to the SDK.

    Steps
    -----
    1. Pass the key, the generation timeout, and two retries
    2. Leave `anthropic-version` unset so the SDK default is the one sent

    Downstream
    ----------
    `_generate_with_anthropic` and `_stream_with_anthropic`.
    """
    # Step 1: Timeout is the generation timeout in seconds.
    # Step 2: No custom anthropic-version header.
    return anthropic.Anthropic(
        api_key=api_key,
        timeout=timeout_seconds,
        max_retries=HOSTED_MAX_RETRIES,
    )


def _anthropic_answer_text(message: Message) -> str:
    """Join Anthropic text blocks and strip, as the old content normalizer did."""
    parts = [block.text for block in message.content if isinstance(block, TextBlock)]
    return "".join(parts).strip()


def _complete_anthropic(client: anthropic.Anthropic, call: ChatCall, prompt: str) -> str:
    """Send one Anthropic completion and return stripped text.

    Story
    -----
    The request carries the model, the token cap, and one user message.
    It does not carry temperature. Grounding comes from the prompt, the
    citations, and the not-in-document check.

    Steps
    -----
    1. Send one user message
    2. Join text blocks

    Downstream
    ----------
    `_generate_with_anthropic`.
    """
    # Step 1: One user message. No temperature and no extra_body.
    message = client.messages.create(
        model=call.model,
        max_tokens=call.max_tokens,
        messages=_user_messages(prompt),
    )
    # Step 2: Join text blocks.
    return _anthropic_answer_text(message)


def _stream_anthropic(client: anthropic.Anthropic, call: ChatCall, prompt: str) -> Iterator[str]:
    """Yield non-empty Anthropic text deltas. Empty deltas are skipped.

    Story
    -----
    The stream uses the same request as the completion: no temperature.

    Steps
    -----
    1. Open the stream with one user message
    2. Yield each non-empty text delta

    Downstream
    ----------
    `_stream_with_anthropic`.
    """
    # Step 1: One user message. No temperature and no extra_body.
    with client.messages.stream(
        model=call.model,
        max_tokens=call.max_tokens,
        messages=_user_messages(prompt),
    ) as stream:
        # Step 2: Skip empty deltas.
        for text in stream.text_stream:
            if text:
                yield text


def _generate_with_anthropic(
    context: str,
    query: str,
    settings: dict[str, Any] | None = None,
) -> str:
    """Generate answer text with the Anthropic SDK.

    Story
    -----
    One user message on the SDK's default API version. Temperature stays
    off. Grounding comes from the prompt, the citations, and the
    not-in-document check.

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
    api_key = require_api_key("anthropic")
    resolved = settings_or_loaded(settings)
    call = chat_call(resolved, model_key="anthropic_model", default_model=DEFAULT_ANTHROPIC_MODEL)
    # Step 2: Send the RAG prompt.
    client = _anthropic_client(api_key=api_key, timeout_seconds=call.timeout_seconds)
    prompt = prompt_for_generation(context, query)
    return _complete_anthropic(client, call, prompt)


def _stream_with_anthropic(
    context: str,
    query: str,
    settings: dict[str, Any] | None = None,
) -> Iterator[str]:
    """Stream plain text chunks from the Anthropic SDK.

    Story
    -----
    Each yielded string is one non-empty text delta.

    Steps
    -----
    1. Require the API key before any client is built
    2. Stream the RAG prompt
    3. Yield each non-empty text delta

    Downstream
    ----------
    `AnthropicLLMProvider.stream`.
    """
    api_key = require_api_key("anthropic")
    resolved = settings_or_loaded(settings)
    call = chat_call(resolved, model_key="anthropic_model", default_model=DEFAULT_ANTHROPIC_MODEL)
    client = _anthropic_client(api_key=api_key, timeout_seconds=call.timeout_seconds)
    prompt = prompt_for_generation(context, query)
    yield from _stream_anthropic(client, call, prompt)


class AnthropicLLMProvider(HostedLLMProvider):
    """Anthropic Claude generator (Haiku default)."""

    label = "Anthropic"
    key_env = "ANTHROPIC_API_KEY"

    def _generate_fn(self, context: str, query: str, settings: dict[str, Any] | None) -> str:
        return _generate_with_anthropic(context=context, query=query, settings=settings)

    def _stream_fn(
        self, context: str, query: str, settings: dict[str, Any] | None
    ) -> Iterator[str]:
        return _stream_with_anthropic(context=context, query=query, settings=settings)
