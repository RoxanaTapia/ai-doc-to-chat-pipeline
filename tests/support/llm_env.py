"""Clear hosted-model environment so provider tests do not leak into each other."""

from __future__ import annotations

import pytest

PROVIDER_ENV = (
    "LLM_PROVIDER",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_MODEL",
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "XAI_API_KEY",
    "XAI_MODEL",
    "DEMO_STUB_LLM",
    "USE_DUMMY_GENERATOR",
)


def clear_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop provider keys and stub flags, then forget the cached generation config."""
    from ai_doc.generation_settings import load_generation_config

    for name in PROVIDER_ENV:
        monkeypatch.delenv(name, raising=False)
    load_generation_config.cache_clear()
