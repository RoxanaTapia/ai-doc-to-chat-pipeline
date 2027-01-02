"""Which model a question uses, and the error when its key is missing."""

import pytest
from fake_clients import FakeOpenAI

import ai_doc.generate.prompt as provider_prompt
import ai_doc.generate.providers as providers
from ai_doc.generate import generate
from ai_doc.generate.providers.openai import _generate_with_openai
from ai_doc.generate.providers.xai import _generate_with_xai
from ai_doc.generation_settings import (
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_XAI_MODEL,
    XAI_BASE_URL,
    load_generation_config,
)


def _joined_answer(context: str, query: str, dummy_mode: bool = True) -> str:
    """Join the generate stream into one answer string."""
    return "".join(generate(context, query, dummy_mode=dummy_mode))


_SAMPLE_SETTINGS = {
    "anthropic_model": "claude-haiku-4-5-20251001",
    "openai_model": "gpt-4.1-mini",
    "xai_model": "grok-4.7",
    "temperature": 0.55,
    "top_p": 0.9,
    "max_new_tokens": 128,
    "do_sample": False,
    "timeout_seconds": 30,
}


def test_resolve_llm_provider_name_env_wins_over_dummy_mode(monkeypatch) -> None:
    """Resolve llm provider name env wins over dummy mode."""
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    assert providers.resolve_llm_provider_name(dummy_mode=True) == "openai"

    monkeypatch.setenv("LLM_PROVIDER", "dummy")
    assert providers.resolve_llm_provider_name(dummy_mode=False) == "dummy"

    monkeypatch.setenv("LLM_PROVIDER", "  XAI  ")
    assert providers.resolve_llm_provider_name(dummy_mode=True) == "xai"


def test_resolve_llm_provider_name_maps_dummy_mode_when_env_unset() -> None:
    """Resolve llm provider name maps dummy mode when env unset."""
    assert providers.resolve_llm_provider_name(dummy_mode=True) == "dummy"
    assert providers.resolve_llm_provider_name(dummy_mode=False) == "anthropic"
    assert DEFAULT_LLM_PROVIDER == "anthropic"


def test_empty_llm_provider_falls_back_to_config_when_dummy_off(monkeypatch) -> None:
    """Empty LLM_PROVIDER uses generation.provider when dummy mode is off."""
    import ai_doc.generation_settings as generation_settings

    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(
        generation_settings,
        "load_yaml_config",
        lambda: {"rag": {"generation": {"provider": "xai"}}},
    )
    load_generation_config.cache_clear()
    try:
        assert providers.resolve_llm_provider_name(dummy_mode=False) == "xai"
        assert providers.resolve_llm_provider_name(dummy_mode=True) == "dummy"
    finally:
        load_generation_config.cache_clear()


@pytest.mark.parametrize(
    ("env_value", "provider_type"),
    [
        ("anthropic", providers.AnthropicLLMProvider),
        ("openai", providers.OpenAILLMProvider),
        ("xai", providers.XAILLMProvider),
        ("ANTHROPIC", providers.AnthropicLLMProvider),
    ],
)
def test_llm_provider_env_selects_each_backend(monkeypatch, env_value, provider_type) -> None:
    """Llm provider env selects each backend."""
    monkeypatch.setenv("LLM_PROVIDER", env_value)
    name = providers.resolve_llm_provider_name(dummy_mode=True)
    assert isinstance(providers.get_llm_provider(name), provider_type)


def test_get_llm_provider_dummy_and_hosted() -> None:
    """Get llm provider dummy and hosted."""
    assert isinstance(providers.get_llm_provider("dummy"), providers.DummyLLMProvider)
    assert isinstance(providers.get_llm_provider("anthropic"), providers.AnthropicLLMProvider)
    assert isinstance(providers.get_llm_provider("openai"), providers.OpenAILLMProvider)
    assert isinstance(providers.get_llm_provider("xai"), providers.XAILLMProvider)


def test_get_llm_provider_unknown_raises_value_error() -> None:
    """Get llm provider unknown raises value error."""
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        providers.get_llm_provider("grok")


@pytest.mark.parametrize(
    ("provider", "key_env", "wrapper"),
    [
        ("anthropic", "ANTHROPIC_API_KEY", "_generate_with_anthropic"),
        ("openai", "OPENAI_API_KEY", "_generate_with_openai"),
        ("xai", "XAI_API_KEY", "_generate_with_xai"),
    ],
)
def test_selected_provider_missing_key_is_a_clear_error(
    monkeypatch, provider, key_env, wrapper
) -> None:
    """The error names the missing key and never builds a client."""

    def _refuse_client(*args, **kwargs):
        raise AssertionError("a missing key must not construct a model client")

    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setattr(providers.anthropic.anthropic, "Anthropic", _refuse_client)
    monkeypatch.setattr(providers.openai.openai, "OpenAI", _refuse_client)
    with pytest.raises(RuntimeError, match=key_env) as exc_info:
        _joined_answer(
            context="Section A says notice period is 30 days.",
            query="What is the notice period?",
            dummy_mode=True,
        )
    message = str(exc_info.value)
    assert f"LLM_PROVIDER={provider}" in message
    assert "not set" in message
    assert wrapper.startswith("_generate_with_")


def test_dummy_mode_answers_without_any_api_key(monkeypatch) -> None:
    """Dummy mode answers without any api key."""

    def _refuse_client(*args, **kwargs):
        raise AssertionError("dummy mode must not construct a model client")

    monkeypatch.setattr(providers.anthropic.anthropic, "Anthropic", _refuse_client)
    monkeypatch.setattr(providers.openai.openai, "OpenAI", _refuse_client)
    answer = _joined_answer(
        context="Section A says notice period is 30 days.",
        query="What is the notice period?",
        dummy_mode=True,
    )
    assert "no AI model is running here" in answer
    assert "live pilot" in answer


def test_load_generation_config_model_defaults_and_env(monkeypatch) -> None:
    """Load generation config model defaults and env."""
    load_generation_config.cache_clear()
    cfg = load_generation_config()
    assert cfg["provider"] == "anthropic"
    assert cfg["anthropic_model"] == DEFAULT_ANTHROPIC_MODEL
    assert cfg["openai_model"] == DEFAULT_OPENAI_MODEL
    assert cfg["xai_model"] == DEFAULT_XAI_MODEL

    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1")
    monkeypatch.setenv("XAI_MODEL", "grok-4")
    load_generation_config.cache_clear()
    cfg = load_generation_config()
    assert cfg["anthropic_model"] == "claude-haiku-4-5"
    assert cfg["openai_model"] == "gpt-4.1"
    assert cfg["xai_model"] == "grok-4"


def test_openai_and_xai_builders_use_fakes_and_their_own_keys(monkeypatch) -> None:
    """Openai and xai builders use fakes and their own keys."""
    created: list[FakeOpenAI] = []

    def _client(**kwargs):
        fake = FakeOpenAI(**kwargs)
        created.append(fake)
        return fake

    monkeypatch.setattr(providers.openai.openai, "OpenAI", _client)
    monkeypatch.setattr(
        provider_prompt, "load_rag_prompt", lambda: "CTX={context}\nQ={question}\nA="
    )
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    monkeypatch.setenv("XAI_API_KEY", "xai-test-key")

    openai_answer = _generate_with_openai(
        "Context text", "Question text", settings=_SAMPLE_SETTINGS
    )
    xai_answer = _generate_with_xai("Context text", "Question text", settings=_SAMPLE_SETTINGS)

    prompt = "CTX=Context text\nQ=Question text\nA="
    assert openai_answer == "Hosted answer."
    assert xai_answer == "Hosted answer."
    assert created[0].init_kwargs["api_key"] == "openai-test-key"
    assert created[0].init_kwargs["timeout"] == 30.0
    assert created[0].init_kwargs["max_retries"] == 2
    assert "base_url" not in created[0].init_kwargs
    openai_request = created[0].requests[0]
    assert openai_request["model"] == "gpt-4.1-mini"
    assert openai_request["max_tokens"] == 128
    assert openai_request["temperature"] == 0.0
    assert "top_p" not in openai_request
    assert openai_request["messages"] == [{"role": "user", "content": prompt}]
    assert created[1].init_kwargs["api_key"] == "xai-test-key"
    assert created[1].init_kwargs["base_url"] == XAI_BASE_URL
    assert created[1].init_kwargs["max_retries"] == 2
    assert created[1].requests[0]["model"] == "grok-4.7"
    assert created[1].requests[0]["messages"] == [{"role": "user", "content": prompt}]
    assert created[1].requests[0]["temperature"] == 0.0
    assert created[1].requests[0]["max_tokens"] == 128
