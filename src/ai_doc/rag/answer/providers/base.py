"""Provider types, the prompt, and which model answers.

The prompt lives in prompt.py. Generation numbers live in call_settings.py.
The API key check lives in api_key.py. The hosted generator lives in hosted.py.
Provider choice lives in factory.py.
"""

from ai_doc.rag.answer.providers.api_key import PROVIDER_API_KEYS, require_api_key
from ai_doc.rag.answer.providers.call_settings import (
    ChatCall,
    as_float,
    as_int,
    chat_call,
    effective_temperature,
    settings_or_loaded,
)
from ai_doc.rag.answer.providers.factory import (
    SUPPORTED_LLM_PROVIDERS,
    LLMProvider,
    get_llm_provider,
    resolve_llm_provider_name,
)
from ai_doc.rag.answer.providers.hosted import (
    HOSTED_MAX_RETRIES,
    HostedLLMProvider,
    stream_with_generate_fallback,
)
from ai_doc.rag.answer.providers.hosted import logger as logger
from ai_doc.rag.answer.providers.prompt import format_prompt, prompt_for_generation
from ai_doc.rag.config import (
    DEFAULT_LLM_PROVIDER,
    DEFAULT_PROMPT_TEMPLATE,
    PROMPTS_PATH,
    load_generation_config,
    load_rag_prompt,
)

__all__ = [
    "DEFAULT_LLM_PROVIDER",
    "DEFAULT_PROMPT_TEMPLATE",
    "HOSTED_MAX_RETRIES",
    "PROVIDER_API_KEYS",
    "PROMPTS_PATH",
    "SUPPORTED_LLM_PROVIDERS",
    "ChatCall",
    "HostedLLMProvider",
    "LLMProvider",
    "as_float",
    "as_int",
    "chat_call",
    "effective_temperature",
    "format_prompt",
    "get_llm_provider",
    "load_generation_config",
    "load_rag_prompt",
    "logger",
    "prompt_for_generation",
    "require_api_key",
    "resolve_llm_provider_name",
    "settings_or_loaded",
    "stream_with_generate_fallback",
]
