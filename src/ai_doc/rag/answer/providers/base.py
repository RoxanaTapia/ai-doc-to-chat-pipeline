"""Shared provider types, the prompt, and which model answers."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ai_doc.rag.config import (
    DEFAULT_LLM_PROVIDER,
    DEFAULT_PROMPT_TEMPLATE,
    PROMPTS_PATH,
    load_generation_config,
    load_rag_prompt,
)

logger = logging.getLogger(__name__)

# ChatAnthropic set max_retries=2. ChatOpenAI left it unset, and the OpenAI
# SDK default is also 2. Pass 2 so a later SDK default cannot drift.
HOSTED_MAX_RETRIES = 2

SUPPORTED_LLM_PROVIDERS = frozenset({"anthropic", "openai", "xai", "dummy"})
PROVIDER_API_KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "xai": "XAI_API_KEY",
}


@runtime_checkable
class LLMProvider(Protocol):
    """Swappable generation backend used by `generate_answer` / `generate_answer_stream`."""

    def generate(self, context: str, query: str) -> str:
        """Return an answer string grounded in `context` for `query`."""
        ...

    def stream(self, context: str, query: str) -> Iterator[str]:
        """Yield answer text chunks for progressive UI (e.g. `st.write_stream`)."""
        ...


def format_prompt(template: str, context: str, query: str) -> str:
    """Render prompt template while supporting `question` and legacy `query` keys."""
    try:
        # Provide both keys so mixed templates using {question} and {query} work.
        return template.format(context=context, question=query, query=query)
    except (KeyError, ValueError) as exc:
        logger.warning("Invalid prompt template; falling back to default template: %s", exc)
        return DEFAULT_PROMPT_TEMPLATE.format(context=context, question=query, query=query)


def prompt_for_generation(context: str, query: str) -> str:
    """Build the RAG prompt from YAML template (or default)."""
    prompt_template = load_rag_prompt() if PROMPTS_PATH.exists() else DEFAULT_PROMPT_TEMPLATE
    return format_prompt(prompt_template, context=context, query=query)


def as_float(value: object) -> float:
    """Read a generation number. Bool is rejected so True does not become 1.0."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"expected a number, got {type(value).__name__}")
    return float(value)


def as_int(value: object) -> int:
    """Read a generation count. Bool is rejected so True does not become 1."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"expected an integer, got {type(value).__name__}")
    return int(value)


def effective_temperature(settings: Mapping[str, object]) -> float:
    """0.0 when sampling is off, so answers stay deterministic."""
    if settings["do_sample"]:
        return as_float(settings["temperature"])
    return 0.0


def require_api_key(provider: str) -> str:
    """Return the selected provider's API key or raise a clear operator error."""
    env_name = PROVIDER_API_KEYS[provider]
    key = (os.getenv(env_name) or "").strip()
    if not key:
        raise RuntimeError(
            f"{env_name} is not set. Add it to your local .env "
            f"(never commit the key). Required when LLM_PROVIDER={provider}."
        )
    return key


@dataclass(frozen=True, kw_only=True)
class ChatCall:
    """The fields sent for one string prompt.

    Story
    -----
    ChatAnthropic and ChatOpenAI turned a plain string into a single user
    message and sent the model, temperature, and max tokens. Timeout and
    retries lived on the client. This record is that same call.

    Steps
    -----
    1. Read the model name for the selected provider
    2. Temperature is 0.0 when `do_sample` is off
    3. Max tokens and timeout come from generation settings

    Downstream
    ----------
    `_complete_anthropic`, `_stream_anthropic`, `complete_openai`, and
    `stream_openai`.
    """

    model: str
    temperature: float
    max_tokens: int
    timeout_seconds: float


def chat_call(settings: Mapping[str, object], *, model_key: str, default_model: str) -> ChatCall:
    """Build one hosted call from generation settings."""
    raw_model = settings.get(model_key)
    model = str(raw_model) if raw_model else default_model
    return ChatCall(
        model=model,
        temperature=effective_temperature(settings),
        max_tokens=as_int(settings["max_new_tokens"]),
        timeout_seconds=as_float(settings["timeout_seconds"]),
    )


def settings_or_loaded(settings: dict[str, Any] | None) -> dict[str, Any]:
    if settings is None:
        return load_generation_config()
    return settings


def stream_with_generate_fallback(
    stream_fn,
    generate_fn,
    *,
    label: str,
) -> Iterator[str]:
    """Yield from `stream_fn`; if stream fails before any chunk, yield `generate_fn()` once."""
    yielded_any = False
    try:
        for chunk in stream_fn():
            yielded_any = True
            yield chunk
    except Exception as exc:
        if yielded_any:
            logger.exception("%s streaming interrupted after partial output: %s", label, exc)
            raise
        logger.warning("%s streaming failed; falling back to generate(): %s", label, exc)
        answer = generate_fn()
        if answer:
            yield answer


class HostedLLMProvider:
    """Hosted generator. A missing API key raises before any request is sent."""

    label = "Hosted"
    key_env = ""

    def __init__(self, settings: dict[str, Any] | None = None) -> None:
        self._settings = settings

    def _generate_fn(self, context: str, query: str, settings: dict[str, Any] | None) -> str:
        raise NotImplementedError

    def _stream_fn(
        self, context: str, query: str, settings: dict[str, Any] | None
    ) -> Iterator[str]:
        raise NotImplementedError

    def generate(self, context: str, query: str) -> str:
        settings = self._settings if self._settings is not None else load_generation_config()
        try:
            return self._generate_fn(context, query, settings)
        except Exception as exc:
            if isinstance(exc, RuntimeError) and self.key_env in str(exc):
                raise
            logger.exception("%s generation failed: %s", self.label, exc)
            raise RuntimeError(f"{self.label} generation unavailable: {exc}") from exc

    def stream(self, context: str, query: str) -> Iterator[str]:
        settings = self._settings if self._settings is not None else load_generation_config()
        yield from stream_with_generate_fallback(
            lambda: self._stream_fn(context, query, settings),
            lambda: self.generate(context, query),
            label=self.label,
        )


def resolve_llm_provider_name(dummy_mode: bool = True) -> str:
    """Pick provider name from env, else map dummy mode to dummy vs the default.

    Resolution:
    1. `LLM_PROVIDER` env (non-empty) wins: anthropic, openai, xai, or dummy
    2. Else `dummy` when `dummy_mode` is set, otherwise `anthropic`
    """
    raw = os.getenv("LLM_PROVIDER")
    if raw is not None and (normalized := raw.strip()):
        return normalized.lower()
    if dummy_mode:
        return "dummy"
    return DEFAULT_LLM_PROVIDER


def get_llm_provider(
    name: str,
    settings: dict[str, Any] | None = None,
) -> LLMProvider:
    """Factory for generation backends selected by `LLM_PROVIDER` / resolve helpers."""
    from ai_doc.rag.answer.providers.anthropic import AnthropicLLMProvider
    from ai_doc.rag.answer.providers.dummy import DummyLLMProvider
    from ai_doc.rag.answer.providers.openai import OpenAILLMProvider
    from ai_doc.rag.answer.providers.xai import XAILLMProvider

    normalized = (name or "").strip().lower()
    if normalized == "dummy":
        return DummyLLMProvider()
    factories = {
        "anthropic": AnthropicLLMProvider,
        "openai": OpenAILLMProvider,
        "xai": XAILLMProvider,
    }
    factory = factories.get(normalized)
    if factory is None:
        raise ValueError(
            f"Unknown LLM provider {normalized!r}. "
            f"Expected one of: {', '.join(sorted(SUPPORTED_LLM_PROVIDERS))}."
        )
    return factory(settings=settings)
