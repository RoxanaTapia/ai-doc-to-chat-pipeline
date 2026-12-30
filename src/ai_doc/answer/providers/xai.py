"""xAI answers through the OpenAI SDK and XAI_BASE_URL."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from ai_doc.answer.providers.api_key import require_api_key
from ai_doc.answer.providers.call_settings import chat_call, settings_or_loaded
from ai_doc.answer.providers.hosted import HostedLLMProvider
from ai_doc.answer.providers.openai import complete_openai, openai_client, stream_openai
from ai_doc.answer.providers.prompt import prompt_for_generation
from ai_doc.generation_settings import DEFAULT_XAI_MODEL, XAI_BASE_URL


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
    api_key = require_api_key("xai")
    resolved = settings_or_loaded(settings)
    call = chat_call(resolved, model_key="xai_model", default_model=DEFAULT_XAI_MODEL)
    client = openai_client(
        api_key=api_key,
        timeout_seconds=call.timeout_seconds,
        base_url=XAI_BASE_URL,
    )
    prompt = prompt_for_generation(context, query)
    return complete_openai(client, call, prompt)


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
    api_key = require_api_key("xai")
    resolved = settings_or_loaded(settings)
    call = chat_call(resolved, model_key="xai_model", default_model=DEFAULT_XAI_MODEL)
    client = openai_client(
        api_key=api_key,
        timeout_seconds=call.timeout_seconds,
        base_url=XAI_BASE_URL,
    )
    prompt = prompt_for_generation(context, query)
    yield from stream_openai(client, call, prompt)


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
