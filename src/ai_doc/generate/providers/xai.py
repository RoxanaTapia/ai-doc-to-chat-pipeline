"""xAI answers through the OpenAI SDK and XAI_BASE_URL."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from ai_doc.generate.providers.hosted import HostedLLMProvider
from ai_doc.generate.providers.openai_compat import (
    XAI_PROVIDER,
    generate_with_openai_compat,
    stream_with_openai_compat,
)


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
    return generate_with_openai_compat(context, query, settings, XAI_PROVIDER)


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
    yield from stream_with_openai_compat(context, query, settings, XAI_PROVIDER)


class XAILLMProvider(HostedLLMProvider):
    """xAI Grok generator."""

    label = "xAI"
    key_env = "XAI_API_KEY"

    def _generate_fn(self, context: str, query: str, settings: dict[str, Any] | None) -> str:
        return _generate_with_xai(context=context, query=query, settings=settings)

    def _stream_fn(
        self, context: str, query: str, settings: dict[str, Any] | None
    ) -> Iterator[str]:
        return _stream_with_xai(context=context, query=query, settings=settings)
