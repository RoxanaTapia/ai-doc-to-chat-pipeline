"""An answer that arrives one piece at a time."""

import time

import pytest
from fake_clients import FakeAnthropic, FakeOpenAI

import ai_doc.answer.generate as generate
import ai_doc.answer.providers as providers
import ai_doc.answer.providers.prompt as provider_prompt
import ai_doc.generation_settings as generation_settings
from ai_doc.answer.providers.anthropic import _stream_with_anthropic
from ai_doc.answer.providers.dummy import DUMMY_UI_RESPONSE, DummyLLMProvider
from ai_doc.answer.providers.openai import _stream_with_openai
from ai_doc.answer.providers.xai import _stream_with_xai
from ai_doc.generation_settings import XAI_BASE_URL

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


def test_generate_answer_stream_dummy_yields_placeholder() -> None:
    """Generate answer stream dummy yields placeholder."""
    chunks = list(
        generate.generate_answer_stream(
            context="Section A says notice period is 30 days.",
            query="What is the notice period?",
            dummy_mode=True,
        )
    )
    assert len(chunks) == 1
    assert "no AI model is running here" in chunks[0]
    assert "live pilot" in chunks[0]


def test_stub_llm_streams_canned_answer_token_by_token(monkeypatch) -> None:
    """Stub llm streams canned answer token by token."""
    monkeypatch.setenv("DEMO_STUB_LLM", "1")
    monkeypatch.delenv("DEMO_STUB_STREAM_DELAY_MS", raising=False)
    chunks = list(
        generate.generate_answer_stream(
            context="Section 4 - Term. Three years from signing.",
            query="How long does this agreement last?",
            dummy_mode=True,
        )
    )
    assert len(chunks) > 1
    assert "".join(chunks).startswith("3 years")


def test_stub_llm_stream_delay_pauses_between_tokens(monkeypatch) -> None:
    """Stub llm stream delay pauses between tokens."""
    monkeypatch.setenv("DEMO_STUB_LLM", "1")
    monkeypatch.setenv("DEMO_STUB_STREAM_DELAY_MS", "20")
    start = time.perf_counter()
    chunks = list(
        generate.generate_answer_stream(
            context="Section 4 - Term. Three years from signing.",
            query="How long does this agreement last?",
            dummy_mode=True,
        )
    )
    elapsed = time.perf_counter() - start
    assert len(chunks) > 1
    assert elapsed >= 0.02 * (len(chunks) - 1)


def test_generate_answer_stream_empty_query_yields_error() -> None:
    """Generate answer stream empty query yields error."""
    chunks = list(
        generate.generate_answer_stream(
            context="Some context",
            query="   ",
            dummy_mode=True,
        )
    )
    assert chunks == ["Please enter a non-empty question."]


def test_dummy_provider_stream_yields_one_chunk() -> None:
    """Dummy provider stream yields one chunk."""
    provider = DummyLLMProvider()
    chunks = list(provider.stream("ctx", "q"))
    assert chunks == [DUMMY_UI_RESPONSE]


def test_stream_with_anthropic_yields_text_deltas(monkeypatch) -> None:
    """Stream with anthropic yields text deltas."""
    created = {}

    def _client(**kwargs):
        fake = FakeAnthropic(**kwargs)
        created["client"] = kwargs
        created["messages"] = fake.messages
        return fake

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setattr(providers.anthropic.anthropic, "Anthropic", _client)
    monkeypatch.setattr(
        generation_settings,
        "load_generation_config",
        lambda: {
            "anthropic_model": "claude-haiku-4-5-20251001",
            "temperature": 0.3,
            "top_p": 0.9,
            "max_new_tokens": 64,
            "do_sample": False,
            "timeout_seconds": 30,
        },
    )
    monkeypatch.setattr(
        provider_prompt, "load_rag_prompt", lambda: "CTX={context}\nQ={question}\nA="
    )

    chunks = list(_stream_with_anthropic("Context text", "Question text"))

    request = created["messages"]._created["request"]
    assert chunks == ["Cited ", "answer."]
    assert created["client"]["api_key"] == "test-key-not-real"
    assert "default_headers" not in created["client"]
    assert request["model"] == "claude-haiku-4-5-20251001"
    assert request["max_tokens"] == 64
    assert "temperature" not in request
    assert "extra_body" not in request
    assert request["messages"] == [
        {"role": "user", "content": "CTX=Context text\nQ=Question text\nA="}
    ]


def test_stream_with_openai_and_xai_yields_text_deltas(monkeypatch) -> None:
    """Stream with openai and xai yields text deltas."""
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

    openai_chunks = list(
        _stream_with_openai("Context text", "Question text", settings=_SAMPLE_SETTINGS)
    )
    xai_chunks = list(_stream_with_xai("Context text", "Question text", settings=_SAMPLE_SETTINGS))

    prompt = "CTX=Context text\nQ=Question text\nA="
    assert openai_chunks == ["Hosted ", "answer."]
    assert xai_chunks == ["Hosted ", "answer."]
    assert created[0].init_kwargs["api_key"] == "openai-test-key"
    assert "base_url" not in created[0].init_kwargs
    assert created[0].requests[0]["stream"] is True
    assert created[0].requests[0]["model"] == "gpt-4.1-mini"
    assert created[0].requests[0]["temperature"] == 0.0
    assert created[0].requests[0]["max_tokens"] == 128
    assert created[0].requests[0]["messages"] == [{"role": "user", "content": prompt}]
    assert created[1].init_kwargs["base_url"] == XAI_BASE_URL
    assert created[1].requests[0]["model"] == "grok-4.7"
    assert created[1].requests[0]["messages"] == [{"role": "user", "content": prompt}]


def test_generate_answer_stream_anthropic_env(monkeypatch) -> None:
    """Generate answer stream anthropic env."""
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    def _fake_stream(context: str, query: str, settings=None):
        yield "chunk-a"
        yield "chunk-b"

    monkeypatch.setattr(providers.anthropic, "_stream_with_anthropic", _fake_stream)

    chunks = list(
        generate.generate_answer_stream(
            context="Clause text",
            query="What applies?",
            dummy_mode=True,
        )
    )
    assert chunks == ["chunk-a", "chunk-b"]


def test_anthropic_provider_stream_falls_back_to_generate(monkeypatch) -> None:
    """Anthropic provider stream falls back to generate."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    def _failing_stream(context: str, query: str, settings=None):
        raise ConnectionError("stream broken")
        yield  # pragma: no cover — make this a generator

    monkeypatch.setattr(providers.anthropic, "_stream_with_anthropic", _failing_stream)
    monkeypatch.setattr(
        providers.anthropic,
        "_generate_with_anthropic",
        lambda context, query, settings=None: "fallback full answer",
    )

    provider = providers.AnthropicLLMProvider(
        settings={
            "anthropic_model": "claude-haiku-4-5-20251001",
            "temperature": 0.3,
            "top_p": 0.9,
            "max_new_tokens": 64,
            "do_sample": False,
            "timeout_seconds": 30,
        }
    )
    chunks = list(provider.stream("Section A: 30 days.", "Notice?"))
    assert chunks == ["fallback full answer"]


def test_generate_answer_stream_openai_falls_back_to_generate(monkeypatch) -> None:
    """Generate answer stream openai falls back to generate."""
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")

    def _failing_stream(context: str, query: str, settings=None):
        raise TimeoutError("stream timed out")
        yield  # pragma: no cover

    monkeypatch.setattr(providers.openai, "_stream_with_openai", _failing_stream)
    monkeypatch.setattr(
        providers.openai,
        "_generate_with_openai",
        lambda context, query, settings=None: "non-stream answer",
    )

    chunks = list(
        generate.generate_answer_stream(
            context="Clause text",
            query="What applies?",
            dummy_mode=True,
        )
    )
    assert chunks == ["non-stream answer"]


def test_stream_does_not_fallback_on_missing_key(monkeypatch) -> None:
    """A missing key must not retry the non-streaming call."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    generate_calls: list[str] = []

    monkeypatch.setattr(
        providers.openai,
        "_generate_with_openai",
        lambda context, query, settings=None: generate_calls.append("generate") or "nope",
    )
    provider = providers.OpenAILLMProvider(settings=_SAMPLE_SETTINGS)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        list(provider.stream("Section A: 30 days.", "Notice?"))
    assert generate_calls == []


def test_stream_does_not_fallback_on_bad_key(monkeypatch) -> None:
    """A bad key must not retry the non-streaming call."""
    monkeypatch.setenv("OPENAI_API_KEY", "bad-key")
    generate_calls: list[str] = []

    def _failing_stream(context: str, query: str, settings=None):
        raise RuntimeError("Incorrect API key provided")
        yield  # pragma: no cover

    monkeypatch.setattr(providers.openai, "_stream_with_openai", _failing_stream)
    monkeypatch.setattr(
        providers.openai,
        "_generate_with_openai",
        lambda context, query, settings=None: generate_calls.append("generate") or "nope",
    )
    provider = providers.OpenAILLMProvider(settings=_SAMPLE_SETTINGS)
    with pytest.raises(RuntimeError, match="Incorrect API key"):
        list(provider.stream("Section A: 30 days.", "Notice?"))
    assert generate_calls == []
