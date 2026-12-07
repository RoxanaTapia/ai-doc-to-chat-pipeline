"""Private PDF Q&A pipeline.

Stages, in the order a question runs: ingest reads the PDF, chunking
cuts pages into chunks, index builds FAISS and BM25, retrieve ranks
chunks and builds context, and answer writes a checked, cited reply.
"""

from ai_doc.rag.answer.generate import generate_answer, generate_answer_stream
from ai_doc.rag.answer.providers import (
    DUMMY_UI_RESPONSE,
    SUPPORTED_LLM_PROVIDERS,
    AnthropicLLMProvider,
    DummyLLMProvider,
    LLMProvider,
    OpenAILLMProvider,
    XAILLMProvider,
    _generate_with_anthropic,
    _generate_with_openai,
    _generate_with_xai,
    _stream_with_anthropic,
    _stream_with_openai,
    _stream_with_xai,
    get_llm_provider,
    resolve_llm_provider_name,
)
from ai_doc.rag.config import (
    APP_ROOT,
    CONFIG_PATH,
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

__all__ = [
    "APP_ROOT",
    "CONFIG_PATH",
    "DEFAULT_ANTHROPIC_MODEL",
    "DEFAULT_LLM_PROVIDER",
    "DEFAULT_OPENAI_MODEL",
    "DEFAULT_PROMPT_TEMPLATE",
    "DEFAULT_XAI_MODEL",
    "DUMMY_UI_RESPONSE",
    "LLMProvider",
    "PROMPTS_PATH",
    "SUPPORTED_LLM_PROVIDERS",
    "XAI_BASE_URL",
    "AnthropicLLMProvider",
    "DummyLLMProvider",
    "OpenAILLMProvider",
    "XAILLMProvider",
    "generate_answer",
    "generate_answer_stream",
    "get_llm_provider",
    "load_generation_config",
    "load_rag_prompt",
    "resolve_llm_provider_name",
    "_generate_with_anthropic",
    "_generate_with_openai",
    "_generate_with_xai",
    "_stream_with_anthropic",
    "_stream_with_openai",
    "_stream_with_xai",
]
