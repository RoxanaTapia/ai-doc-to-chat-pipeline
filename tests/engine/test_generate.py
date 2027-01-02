"""A finished answer from the stub generator and from each hosted model."""

import pytest
from fake_clients import FakeAnthropic, FakeOpenAI

import ai_doc.answer.generate as generate
import ai_doc.answer.providers as providers
import ai_doc.answer.providers.prompt as provider_prompt
import ai_doc.generation_settings as generation_settings
from ai_doc.answer.providers.anthropic import (
    AnthropicLLMProvider,
    _generate_with_anthropic,
    _stream_with_anthropic,
)
from ai_doc.answer.providers.openai import _generate_with_openai
from ai_doc.answer.providers.xai import _generate_with_xai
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


def test_answer_package_exposes_generate_entry() -> None:
    """The answer package is the generate entry the demo can call."""
    from ai_doc.answer import generate_answer, generate_answer_stream

    assert generate_answer is not None
    assert callable(generate_answer)
    assert callable(generate_answer_stream)
    answer = generate_answer(
        context="Section A says notice period is 30 days.",
        query="What is the notice period?",
        dummy_mode=True,
    )
    assert "no AI model is running here" in answer
    chunks = list(
        generate_answer_stream(
            context="Section A says notice period is 30 days.",
            query="What is the notice period?",
            dummy_mode=True,
        )
    )
    assert chunks
    assert "no AI model is running here" in "".join(chunks)


def test_generate_answer_dummy_mode_returns_placeholder() -> None:
    """Generate answer dummy mode returns placeholder."""
    answer = generate.generate_answer(
        context="Section A says notice period is 30 days.",
        query="What is the notice period?",
        dummy_mode=True,
    )
    assert "no AI model is running here" in answer
    assert "live pilot" in answer


def test_generate_answer_real_mode_uses_anthropic_by_default(monkeypatch) -> None:
    """Generate answer real mode uses anthropic by default."""
    captured = {}

    def _fake_generate(context: str, query: str, settings=None) -> str:
        captured["context"] = context
        captured["query"] = query
        captured["settings"] = settings
        return "final from anthropic"

    monkeypatch.setattr(providers.anthropic, "_generate_with_anthropic", _fake_generate)

    answer = generate.generate_answer(
        context="Clause 5: Non-compete applies for 3 years.",
        query="Summarize restrictions.",
        dummy_mode=False,
    )

    assert answer == "final from anthropic"
    assert captured["query"] == "Summarize restrictions."
    assert "Clause 5" in captured["context"]
    assert isinstance(captured["settings"], dict)


def test_generate_answer_llm_provider_dummy_env(monkeypatch) -> None:
    """Generate answer llm provider dummy env."""
    monkeypatch.setenv("LLM_PROVIDER", "dummy")
    answer = generate.generate_answer(
        context="Section A says notice period is 30 days.",
        query="What is the notice period?",
        dummy_mode=False,
    )
    assert "no AI model is running here" in answer


def test_generate_answer_llm_provider_anthropic_env(monkeypatch) -> None:
    """Generate answer llm provider anthropic env."""
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(
        providers.anthropic,
        "_generate_with_anthropic",
        lambda context, query, settings=None: "via anthropic",
    )
    answer = generate.generate_answer(
        context="Clause text",
        query="What applies?",
        dummy_mode=True,
    )
    assert answer == "via anthropic"


def test_generate_with_anthropic_respects_config_and_prompt(monkeypatch) -> None:
    """Generate with anthropic respects config and prompt."""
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
            "temperature": 0.55,
            "top_p": 0.9,
            "max_new_tokens": 128,
            "do_sample": False,
            "timeout_seconds": 30,
        },
    )
    monkeypatch.setattr(
        provider_prompt,
        "load_rag_prompt",
        lambda: "CTX={context}\nQ={question}\nA=",
    )

    output = _generate_with_anthropic("Context text", "Question text")

    request = created["messages"]._created["request"]
    assert output == "Cited answer."
    assert created["client"]["api_key"] == "test-key-not-real"
    assert created["client"]["timeout"] == 30.0
    assert created["client"]["max_retries"] == 2
    assert "default_headers" not in created["client"]
    assert request["model"] == "claude-haiku-4-5-20251001"
    assert request["max_tokens"] == 128
    assert "top_p" not in request
    assert "temperature" not in request
    assert "extra_body" not in request
    assert request["messages"] == [
        {"role": "user", "content": "CTX=Context text\nQ=Question text\nA="}
    ]


def test_anthropic_wire_omits_temperature_openai_and_xai_keep_it(monkeypatch) -> None:
    """The Anthropic HTTP request has no temperature and uses the SDK API version.

    OpenAI and xAI still send the configured temperature on their own requests.
    """
    import json

    import anthropic
    import httpx2
    import openai

    sampling = {**_SAMPLE_SETTINGS, "do_sample": True, "temperature": 0.55}
    anthropic_requests: list[httpx2.Request] = []
    chat_requests: list[httpx2.Request] = []
    anthropic_init: dict = {}

    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-4-5-20251001",
        "content": [{"type": "text", "text": "cited"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    completion = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4.1-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "cited"},
                "finish_reason": "stop",
            }
        ],
    }
    stream_body = (
        "event: message_start\n"
        'data: {"type":"message_start","message":{"id":"msg_1","type":"message",'
        '"role":"assistant","model":"claude-haiku-4-5-20251001","content":[],'
        '"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":1}}}\n\n'
        "event: content_block_start\n"
        'data: {"type":"content_block_start","index":0,'
        '"content_block":{"type":"text","text":""}}\n\n'
        "event: content_block_delta\n"
        'data: {"type":"content_block_delta","index":0,'
        '"delta":{"type":"text_delta","text":"cited"}}\n\n'
        "event: message_delta\n"
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},'
        '"usage":{"output_tokens":1}}\n\n'
        "event: message_stop\n"
        'data: {"type":"message_stop"}\n\n'
    )

    class _AnthropicCapture(httpx2.BaseTransport):
        def handle_request(self, request: httpx2.Request) -> httpx2.Response:
            anthropic_requests.append(request)
            payload = json.loads(request.content)
            if payload.get("stream"):
                return httpx2.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=stream_body.encode(),
                    request=request,
                )
            return httpx2.Response(200, json=message, request=request)

    class _ChatCapture(httpx2.BaseTransport):
        def handle_request(self, request: httpx2.Request) -> httpx2.Response:
            chat_requests.append(request)
            return httpx2.Response(200, json=completion, request=request)

    real_anthropic = anthropic.Anthropic
    real_openai = openai.OpenAI

    def anthropic_factory(**kwargs):
        anthropic_init.update(kwargs)
        kwargs["http_client"] = httpx2.Client(transport=_AnthropicCapture())
        return real_anthropic(**kwargs)

    def openai_factory(**kwargs):
        kwargs["http_client"] = httpx2.Client(transport=_ChatCapture())
        return real_openai(**kwargs)

    monkeypatch.setattr(providers.anthropic.anthropic, "Anthropic", anthropic_factory)
    monkeypatch.setattr(providers.openai.openai, "OpenAI", openai_factory)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    monkeypatch.setenv("XAI_API_KEY", "xai-test-key")
    monkeypatch.setattr(provider_prompt, "load_rag_prompt", lambda: "Q={question}")

    stock = real_anthropic(
        api_key="test-key-not-real",
        http_client=httpx2.Client(transport=_AnthropicCapture()),
    )
    sdk_version = stock.default_headers["anthropic-version"]

    assert _generate_with_anthropic("Context", "Question", sampling) == "cited"
    assert list(_stream_with_anthropic("Context", "Question", sampling)) == ["cited"]
    assert _generate_with_openai("Context", "Question", sampling) == "cited"
    assert _generate_with_xai("Context", "Question", sampling) == "cited"

    assert "default_headers" not in anthropic_init
    for request in anthropic_requests:
        body = json.loads(request.content)
        assert "temperature" not in body
        assert "top_p" not in body
        assert "top_k" not in body
        assert request.headers["anthropic-version"] == sdk_version

    openai_body = json.loads(chat_requests[0].content)
    xai_body = json.loads(chat_requests[1].content)
    assert openai_body["temperature"] == 0.55
    assert xai_body["temperature"] == 0.55


def test_generate_with_anthropic_missing_api_key_raises(monkeypatch) -> None:
    """Generate with anthropic missing api key raises."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        _generate_with_anthropic("context", "query")


def test_anthropic_provider_generate_routes_and_invokes(monkeypatch) -> None:
    """Anthropic provider generate routes and invokes."""
    captured = {}

    def _fake_generate(context: str, query: str, settings=None) -> str:
        captured["context"] = context
        captured["query"] = query
        captured["settings"] = settings
        return "anthropic answer"

    monkeypatch.setattr(providers.anthropic, "_generate_with_anthropic", _fake_generate)
    provider = AnthropicLLMProvider(
        settings={
            "anthropic_model": "claude-haiku-4-5-20251001",
            "temperature": 0.3,
            "top_p": 0.9,
            "max_new_tokens": 64,
            "do_sample": False,
            "timeout_seconds": 30,
        }
    )
    answer = provider.generate("Section A: 30 days notice.", "Notice period?")
    assert answer == "anthropic answer"
    assert captured["query"] == "Notice period?"
    assert "30 days" in captured["context"]


def test_generate_answer_empty_context_uses_refusal_copy() -> None:
    """Generate answer empty context uses refusal copy."""
    from ai_doc.answer.checks import INSUFFICIENT_CONTEXT_ANSWER, is_insufficient_answer

    answer = generate.generate_answer(
        context="   ",
        query="Does this specify liquidated damages?",
        dummy_mode=True,
    )
    assert answer == INSUFFICIENT_CONTEXT_ANSWER
    assert is_insufficient_answer(answer)


def test_do_sample_sends_configured_temperature(monkeypatch) -> None:
    """When sampling is on, OpenAI and xAI send that temperature. Anthropic omits it."""
    sampling = {**_SAMPLE_SETTINGS, "do_sample": True, "temperature": 0.55}
    anthropic_seen: dict = {}
    openai_seen: list[FakeOpenAI] = []

    def _anthropic_client(**kwargs):
        fake = FakeAnthropic(**kwargs)
        anthropic_seen["messages"] = fake.messages
        return fake

    def _openai_client(**kwargs):
        fake = FakeOpenAI(**kwargs)
        openai_seen.append(fake)
        return fake

    monkeypatch.setattr(providers.anthropic.anthropic, "Anthropic", _anthropic_client)
    monkeypatch.setattr(providers.openai.openai, "OpenAI", _openai_client)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    monkeypatch.setenv("XAI_API_KEY", "xai-test-key")

    _generate_with_anthropic("ctx", "q", settings=sampling)
    _generate_with_openai("ctx", "q", settings=sampling)
    _generate_with_xai("ctx", "q", settings=sampling)

    request = anthropic_seen["messages"]._created["request"]
    assert "temperature" not in request
    assert "extra_body" not in request
    assert openai_seen[0].requests[0]["temperature"] == 0.55
    assert openai_seen[1].requests[0]["temperature"] == 0.55
    assert openai_seen[1].init_kwargs["base_url"] == XAI_BASE_URL
