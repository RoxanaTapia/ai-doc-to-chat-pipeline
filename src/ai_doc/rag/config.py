"""Config and prompt loaders for the RAG generation stack.

Paths and YAML live in yaml_config.py. Retrieval knobs live in retrieval_settings.py.
The prompt template lives in prompt_template.py. Generation settings live in generation_settings.py.
"""

from ai_doc.rag.generation_settings import (
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_XAI_MODEL,
    XAI_BASE_URL,
    load_generation_config,
)
from ai_doc.rag.generation_settings import logger as logger
from ai_doc.rag.prompt_template import DEFAULT_PROMPT_TEMPLATE, load_rag_prompt
from ai_doc.rag.retrieval_settings import (
    RetrievalConfig,
    RetrievalSettings,
    load_retrieval_settings,
)
from ai_doc.rag.yaml_config import APP_ROOT, CONFIG_PATH, PROMPTS_PATH, load_yaml_config

__all__ = [
    "APP_ROOT",
    "CONFIG_PATH",
    "DEFAULT_ANTHROPIC_MODEL",
    "DEFAULT_LLM_PROVIDER",
    "DEFAULT_OPENAI_MODEL",
    "DEFAULT_PROMPT_TEMPLATE",
    "DEFAULT_XAI_MODEL",
    "PROMPTS_PATH",
    "RetrievalConfig",
    "RetrievalSettings",
    "XAI_BASE_URL",
    "load_generation_config",
    "load_rag_prompt",
    "load_retrieval_settings",
    "load_yaml_config",
    "logger",
]
