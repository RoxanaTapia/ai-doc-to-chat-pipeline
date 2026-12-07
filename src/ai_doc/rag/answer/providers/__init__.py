"""Hosted answer models: one module per provider."""

from ai_doc.rag.answer.providers.anthropic import (
    AnthropicLLMProvider,
    _generate_with_anthropic,
    _stream_with_anthropic,
)
from ai_doc.rag.answer.providers.base import (
    SUPPORTED_LLM_PROVIDERS,
    LLMProvider,
    get_llm_provider,
    resolve_llm_provider_name,
)
from ai_doc.rag.answer.providers.dummy import DUMMY_UI_RESPONSE, DummyLLMProvider
from ai_doc.rag.answer.providers.openai import (
    OpenAILLMProvider,
    _generate_with_openai,
    _stream_with_openai,
)
from ai_doc.rag.answer.providers.xai import (
    XAILLMProvider,
    _generate_with_xai,
    _stream_with_xai,
)

__all__ = [
    "DUMMY_UI_RESPONSE",
    "LLMProvider",
    "SUPPORTED_LLM_PROVIDERS",
    "AnthropicLLMProvider",
    "DummyLLMProvider",
    "OpenAILLMProvider",
    "XAILLMProvider",
    "_generate_with_anthropic",
    "_generate_with_openai",
    "_generate_with_xai",
    "_stream_with_anthropic",
    "_stream_with_openai",
    "_stream_with_xai",
    "get_llm_provider",
    "resolve_llm_provider_name",
]
