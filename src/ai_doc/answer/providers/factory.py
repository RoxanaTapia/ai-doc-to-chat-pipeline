"""Pick the generation backend from LLM_PROVIDER or dummy mode.

Story: an explicit provider name wins; otherwise dummy mode chooses dummy or config.
Steps: resolve the name, then construct that provider.
Downstream: generate_answer asks for the provider once per call.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any, Protocol, runtime_checkable

SUPPORTED_LLM_PROVIDERS = frozenset({"anthropic", "openai", "xai", "dummy"})


@runtime_checkable
class LLMProvider(Protocol):
    """Swappable generation backend used by `generate_answer` / `generate_answer_stream`."""

    def generate(self, context: str, query: str) -> str:
        """Return an answer string grounded in `context` for `query`."""
        ...

    def stream(self, context: str, query: str) -> Iterator[str]:
        """Yield answer text chunks for progressive UI (e.g. `st.write_stream`)."""
        ...


def resolve_llm_provider_name(dummy_mode: bool = True) -> str:
    """Pick provider name from env, else map dummy mode to dummy vs the default.

    Resolution:
    1. `LLM_PROVIDER` env (non-empty) wins: anthropic, openai, xai, or dummy
    2. Else `dummy` when `dummy_mode` is set
    3. Else `generation.provider` from configs/config.yaml (default anthropic)
    """
    raw = os.getenv("LLM_PROVIDER")
    if raw is not None and (normalized := raw.strip()):
        return normalized.lower()
    if dummy_mode:
        return "dummy"
    from ai_doc.generation_settings import load_generation_config

    return str(load_generation_config()["provider"]).lower()


def get_llm_provider(
    name: str,
    settings: dict[str, Any] | None = None,
) -> LLMProvider:
    """Factory for generation backends selected by `LLM_PROVIDER` / resolve helpers."""
    from ai_doc.answer.providers.anthropic import AnthropicLLMProvider
    from ai_doc.answer.providers.dummy import DummyLLMProvider
    from ai_doc.answer.providers.openai import OpenAILLMProvider
    from ai_doc.answer.providers.xai import XAILLMProvider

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
