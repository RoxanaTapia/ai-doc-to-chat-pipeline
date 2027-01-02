"""OpenAI chat answers, one user message, with temperature."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import openai

from ai_doc.generate.providers.hosted import HostedLLMProvider
from ai_doc.generate.providers.openai_compat import (
    OPENAI_PROVIDER,
    complete_openai,
    generate_with_openai_compat,
    openai_client,
    stream_openai,
    stream_with_openai_compat,
)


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
    return generate_with_openai_compat(context, query, settings, OPENAI_PROVIDER)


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
    yield from stream_with_openai_compat(context, query, settings, OPENAI_PROVIDER)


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


__all__ = [
    "OpenAILLMProvider",
    "_generate_with_openai",
    "_stream_with_openai",
    "complete_openai",
    "openai",
    "openai_client",
    "stream_openai",
]
