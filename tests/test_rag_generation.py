import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import ai_doc.rag as rag  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_llm_provider_env(monkeypatch) -> None:
    """Keep provider selection tests independent of the host env. No live API calls."""
    for name in (
        "LLM_PROVIDER",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_MODEL",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "XAI_API_KEY",
        "XAI_MODEL",
        "DEMO_STUB_LLM",
        "USE_DUMMY_GENERATOR",
    ):
        monkeypatch.delenv(name, raising=False)
    rag.load_generation_config.cache_clear()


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


def test_generate_answer_dummy_mode_returns_placeholder() -> None:
    answer = rag.generate_answer(
        context="Section A says notice period is 30 days.",
        query="What is the notice period?",
        dummy_mode=True,
    )
    assert "no AI model is running here" in answer
    assert "live pilot" in answer


def test_generate_answer_real_mode_uses_anthropic_by_default(monkeypatch) -> None:
    captured = {}

    def _fake_generate(context: str, query: str, settings=None) -> str:
        captured["context"] = context
        captured["query"] = query
        captured["settings"] = settings
        return "final from anthropic"

    monkeypatch.setattr(rag.providers, "_generate_with_anthropic", _fake_generate)

    answer = rag.generate_answer(
        context="Clause 5: Non-compete applies for 3 years.",
        query="Summarize restrictions.",
        dummy_mode=False,
    )

    assert answer == "final from anthropic"
    assert captured["query"] == "Summarize restrictions."
    assert "Clause 5" in captured["context"]
    assert isinstance(captured["settings"], dict)


def test_resolve_llm_provider_name_env_wins_over_dummy_mode(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    assert rag.resolve_llm_provider_name(dummy_mode=True) == "openai"

    monkeypatch.setenv("LLM_PROVIDER", "dummy")
    assert rag.resolve_llm_provider_name(dummy_mode=False) == "dummy"

    monkeypatch.setenv("LLM_PROVIDER", "  XAI  ")
    assert rag.resolve_llm_provider_name(dummy_mode=True) == "xai"


def test_resolve_llm_provider_name_maps_dummy_mode_when_env_unset() -> None:
    assert rag.resolve_llm_provider_name(dummy_mode=True) == "dummy"
    assert rag.resolve_llm_provider_name(dummy_mode=False) == "anthropic"
    assert rag.DEFAULT_LLM_PROVIDER == "anthropic"


@pytest.mark.parametrize(
    ("env_value", "provider_type"),
    [
        ("anthropic", rag.AnthropicLLMProvider),
        ("openai", rag.OpenAILLMProvider),
        ("xai", rag.XAILLMProvider),
        ("ANTHROPIC", rag.AnthropicLLMProvider),
    ],
)
def test_llm_provider_env_selects_each_backend(monkeypatch, env_value, provider_type) -> None:
    monkeypatch.setenv("LLM_PROVIDER", env_value)
    name = rag.resolve_llm_provider_name(dummy_mode=True)
    assert isinstance(rag.get_llm_provider(name), provider_type)


def test_get_llm_provider_dummy_and_hosted() -> None:
    assert isinstance(rag.get_llm_provider("dummy"), rag.DummyLLMProvider)
    assert isinstance(rag.get_llm_provider("anthropic"), rag.AnthropicLLMProvider)
    assert isinstance(rag.get_llm_provider("openai"), rag.OpenAILLMProvider)
    assert isinstance(rag.get_llm_provider("xai"), rag.XAILLMProvider)


def test_get_llm_provider_unknown_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        rag.get_llm_provider("grok")


def test_generate_answer_llm_provider_dummy_env(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "dummy")
    answer = rag.generate_answer(
        context="Section A says notice period is 30 days.",
        query="What is the notice period?",
        dummy_mode=False,
    )
    assert "no AI model is running here" in answer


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
    monkeypatch.setattr(rag.providers.anthropic, "Anthropic", _refuse_client)
    monkeypatch.setattr(rag.providers.openai, "OpenAI", _refuse_client)
    with pytest.raises(RuntimeError, match=key_env) as exc_info:
        rag.generate_answer(
            context="Section A says notice period is 30 days.",
            query="What is the notice period?",
            dummy_mode=True,
        )
    message = str(exc_info.value)
    assert f"LLM_PROVIDER={provider}" in message
    assert "not set" in message
    assert wrapper.startswith("_generate_with_")


def test_dummy_mode_answers_without_any_api_key(monkeypatch) -> None:
    def _refuse_client(*args, **kwargs):
        raise AssertionError("dummy mode must not construct a model client")

    monkeypatch.setattr(rag.providers.anthropic, "Anthropic", _refuse_client)
    monkeypatch.setattr(rag.providers.openai, "OpenAI", _refuse_client)
    answer = rag.generate_answer(
        context="Section A says notice period is 30 days.",
        query="What is the notice period?",
        dummy_mode=True,
    )
    assert "no AI model is running here" in answer
    assert "live pilot" in answer


def test_generate_answer_llm_provider_anthropic_env(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(
        rag.providers,
        "_generate_with_anthropic",
        lambda context, query, settings=None: "via anthropic",
    )
    answer = rag.generate_answer(
        context="Clause text",
        query="What applies?",
        dummy_mode=True,
    )
    assert answer == "via anthropic"


def _anthropic_message(text: str):
    from anthropic.types import Message, TextBlock, Usage

    return Message(
        id="msg_test",
        type="message",
        content=[TextBlock(type="text", text=text)],
        model="claude-haiku-4-5-20251001",
        role="assistant",
        stop_reason="end_turn",
        usage=Usage(input_tokens=3, output_tokens=2),
    )


class _FakeAnthropicMessages:
    def __init__(self, created: dict) -> None:
        self._created = created

    def create(self, **kwargs):
        self._created["request"] = kwargs
        return _anthropic_message(" Cited answer. ")

    def stream(self, **kwargs):
        self._created["request"] = kwargs
        return _FakeAnthropicStream()


class _FakeAnthropicStream:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    @property
    def text_stream(self):
        yield ""
        yield "Cited "
        yield "answer."


class _FakeAnthropic:
    def __init__(self, **kwargs) -> None:
        self.init_kwargs = kwargs
        self.messages = _FakeAnthropicMessages(kwargs)


def test_generate_with_anthropic_respects_config_and_prompt(monkeypatch) -> None:
    created = {}

    def _client(**kwargs):
        fake = _FakeAnthropic(**kwargs)
        created["client"] = kwargs
        created["messages"] = fake.messages
        return fake

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setattr(rag.providers.anthropic, "Anthropic", _client)
    monkeypatch.setattr(
        rag.providers,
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
        rag.providers,
        "load_rag_prompt",
        lambda: "CTX={context}\nQ={question}\nA=",
    )

    output = rag._generate_with_anthropic("Context text", "Question text")

    request = created["messages"]._created["request"]
    assert output == "Cited answer."
    assert created["client"]["api_key"] == "test-key-not-real"
    assert created["client"]["timeout"] == 30.0
    assert created["client"]["max_retries"] == 2
    assert created["client"]["default_headers"]["anthropic-version"] == "2023-06-01"
    assert request["model"] == "claude-haiku-4-5-20251001"
    assert request["max_tokens"] == 128
    # Haiku 4.5 rejects temperature + top_p together; we send temperature only.
    assert "top_p" not in request
    assert "temperature" not in request
    assert request["extra_body"] == {"temperature": 0.0}
    assert request["messages"] == [
        {"role": "user", "content": "CTX=Context text\nQ=Question text\nA="}
    ]


def _sampling_temperature(payload: dict) -> float | None:
    """Temperature as sent: named arg on older SDKs, extra_body on anthropic>=1."""
    if "temperature" in payload:
        return payload["temperature"]
    extra = payload.get("extra_body") or {}
    return extra.get("temperature")


def _sampling_keys(payload: dict) -> set[str]:
    extra = payload.get("extra_body") or {}
    return {key for key in ("temperature", "top_p", "top_k") if key in payload or key in extra}


def test_haiku_temperature_stays_on_sampling_api_version(monkeypatch) -> None:
    """Reproduce the live 400 and require the request that Haiku 4.5 accepts.

    anthropic>=1 drops temperature as a named argument, so the call puts it in
    extra_body and the SDK merges that into the JSON body. anthropic 2.x then
    sends API version 2026-10-21, and that version returns
    ``temperature: Extra inputs are not permitted`` for every model, including
    claude-haiku-4-5-20251001. The client pins 2023-06-01, which still honors
    temperature 0.
    """
    import anthropic
    import httpx2

    # Installed 1.x still reads this constant. Force the 2.x default so the
    # test fails if the client stops pinning the header.
    monkeypatch.setattr(anthropic._client, "ANTHROPIC_API_VERSION", "2026-10-21")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setattr(
        rag.providers,
        "load_rag_prompt",
        lambda: "Q={question}",
    )

    captured: dict = {}
    real_client = anthropic.Anthropic

    def factory(**kwargs):
        client = real_client(**kwargs)
        captured["init"] = kwargs
        captured["version"] = client.default_headers.get("anthropic-version")

        def create(**create_kwargs):
            captured["kwargs"] = create_kwargs
            temperature = _sampling_temperature(create_kwargs)
            version = client.default_headers.get("anthropic-version")
            if version != "2023-06-01" and temperature is not None:
                request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
                body = {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "temperature: Extra inputs are not permitted",
                    },
                }
                response = httpx2.Response(400, request=request, json=body)
                raise anthropic.BadRequestError(
                    "temperature: Extra inputs are not permitted",
                    response=response,
                    body=body,
                )
            return _anthropic_message("cited")

        client.messages.create = create
        return client

    monkeypatch.setattr(rag.providers.anthropic, "Anthropic", factory)

    settings = {
        "temperature": 0.55,
        "top_p": 0.9,
        "max_new_tokens": 128,
        "do_sample": False,
        "timeout_seconds": 30,
    }
    answer = rag._generate_with_anthropic("Context text", "What is the notice period?", settings)

    assert rag.DEFAULT_ANTHROPIC_MODEL == "claude-haiku-4-5-20251001"
    assert answer == "cited"
    assert captured["version"] == "2023-06-01"
    assert captured["init"]["timeout"] == 30.0
    assert captured["init"]["max_retries"] == 2
    assert captured["init"]["default_headers"]["anthropic-version"] == "2023-06-01"
    assert captured["kwargs"]["model"] == "claude-haiku-4-5-20251001"
    assert captured["kwargs"]["max_tokens"] == 128
    assert captured["kwargs"]["messages"] == [
        {"role": "user", "content": "Q=What is the notice period?"}
    ]
    # do_sample false stays deterministic; top_p is not sent with temperature.
    assert _sampling_temperature(captured["kwargs"]) == 0.0
    assert _sampling_keys(captured["kwargs"]) == {"temperature"}


def test_generate_with_anthropic_missing_api_key_raises(monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        rag._generate_with_anthropic("context", "query")


def test_anthropic_provider_generate_routes_and_invokes(monkeypatch) -> None:
    captured = {}

    def _fake_generate(context: str, query: str, settings=None) -> str:
        captured["context"] = context
        captured["query"] = query
        captured["settings"] = settings
        return "anthropic answer"

    monkeypatch.setattr(rag.providers, "_generate_with_anthropic", _fake_generate)
    provider = rag.AnthropicLLMProvider(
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


def test_load_generation_config_model_defaults_and_env(monkeypatch) -> None:
    rag.load_generation_config.cache_clear()
    cfg = rag.load_generation_config()
    assert cfg["provider"] == "anthropic"
    assert cfg["anthropic_model"] == rag.DEFAULT_ANTHROPIC_MODEL
    assert cfg["openai_model"] == rag.DEFAULT_OPENAI_MODEL
    assert cfg["xai_model"] == rag.DEFAULT_XAI_MODEL

    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1")
    monkeypatch.setenv("XAI_MODEL", "grok-4")
    rag.load_generation_config.cache_clear()
    cfg = rag.load_generation_config()
    assert cfg["anthropic_model"] == "claude-haiku-4-5"
    assert cfg["openai_model"] == "gpt-4.1"
    assert cfg["xai_model"] == "grok-4"


class _FakeOpenAI:
    """Captures the OpenAI client constructor and the chat completion request."""

    def __init__(self, **kwargs) -> None:
        self.init_kwargs = kwargs
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if kwargs.get("stream"):
            return _FakeOpenAIStream(
                [
                    SimpleNamespace(choices=[]),
                    SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=""))]),
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="Hosted "))]
                    ),
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="answer."))]
                    ),
                ]
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=" Hosted answer. "))]
        )


class _FakeOpenAIStream:
    """List of deltas with the `close` the OpenAI stream object provides."""

    def __init__(self, chunks: list) -> None:
        self._chunks = chunks
        self.closed = False

    def __iter__(self):
        return iter(self._chunks)

    def close(self) -> None:
        self.closed = True


def test_openai_and_xai_builders_use_fakes_and_their_own_keys(monkeypatch) -> None:
    created: list[_FakeOpenAI] = []

    def _client(**kwargs):
        fake = _FakeOpenAI(**kwargs)
        created.append(fake)
        return fake

    monkeypatch.setattr(rag.providers.openai, "OpenAI", _client)
    monkeypatch.setattr(rag.providers, "load_rag_prompt", lambda: "CTX={context}\nQ={question}\nA=")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    monkeypatch.setenv("XAI_API_KEY", "xai-test-key")

    openai_answer = rag._generate_with_openai(
        "Context text", "Question text", settings=_SAMPLE_SETTINGS
    )
    xai_answer = rag._generate_with_xai("Context text", "Question text", settings=_SAMPLE_SETTINGS)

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
    assert created[1].init_kwargs["base_url"] == rag.XAI_BASE_URL
    assert created[1].init_kwargs["max_retries"] == 2
    assert created[1].requests[0]["model"] == "grok-4.7"
    assert created[1].requests[0]["messages"] == [{"role": "user", "content": prompt}]
    assert created[1].requests[0]["temperature"] == 0.0
    assert created[1].requests[0]["max_tokens"] == 128


def test_generate_answer_stream_dummy_yields_placeholder() -> None:
    chunks = list(
        rag.generate_answer_stream(
            context="Section A says notice period is 30 days.",
            query="What is the notice period?",
            dummy_mode=True,
        )
    )
    assert len(chunks) == 1
    assert "no AI model is running here" in chunks[0]
    assert "live pilot" in chunks[0]


def test_stub_llm_streams_canned_answer_token_by_token(monkeypatch) -> None:
    monkeypatch.setenv("DEMO_STUB_LLM", "1")
    monkeypatch.delenv("DEMO_STUB_STREAM_DELAY_MS", raising=False)
    chunks = list(
        rag.generate_answer_stream(
            context="Section 4 - Term. Three years from signing.",
            query="How long does this agreement last?",
            dummy_mode=True,
        )
    )
    assert len(chunks) > 1
    assert "".join(chunks).startswith("3 years")


def test_stub_llm_stream_delay_pauses_between_tokens(monkeypatch) -> None:
    monkeypatch.setenv("DEMO_STUB_LLM", "1")
    monkeypatch.setenv("DEMO_STUB_STREAM_DELAY_MS", "20")
    start = time.perf_counter()
    chunks = list(
        rag.generate_answer_stream(
            context="Section 4 - Term. Three years from signing.",
            query="How long does this agreement last?",
            dummy_mode=True,
        )
    )
    elapsed = time.perf_counter() - start
    assert len(chunks) > 1
    assert elapsed >= 0.02 * (len(chunks) - 1)


def test_generate_answer_empty_context_uses_refusal_copy() -> None:
    from ai_doc.rag.citations import INSUFFICIENT_CONTEXT_ANSWER, is_insufficient_answer

    answer = rag.generate_answer(
        context="   ",
        query="Does this specify liquidated damages?",
        dummy_mode=True,
    )
    assert answer == INSUFFICIENT_CONTEXT_ANSWER
    assert is_insufficient_answer(answer)


def test_generate_answer_stream_empty_query_yields_error() -> None:
    chunks = list(
        rag.generate_answer_stream(
            context="Some context",
            query="   ",
            dummy_mode=True,
        )
    )
    assert chunks == ["Please enter a non-empty question."]


def test_dummy_provider_stream_yields_one_chunk() -> None:
    provider = rag.DummyLLMProvider()
    chunks = list(provider.stream("ctx", "q"))
    assert chunks == [rag.DUMMY_UI_RESPONSE]


def test_stream_with_anthropic_yields_text_deltas(monkeypatch) -> None:
    created = {}

    def _client(**kwargs):
        fake = _FakeAnthropic(**kwargs)
        created["client"] = kwargs
        created["messages"] = fake.messages
        return fake

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setattr(rag.providers.anthropic, "Anthropic", _client)
    monkeypatch.setattr(
        rag.providers,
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
    monkeypatch.setattr(rag.providers, "load_rag_prompt", lambda: "CTX={context}\nQ={question}\nA=")

    chunks = list(rag._stream_with_anthropic("Context text", "Question text"))

    request = created["messages"]._created["request"]
    assert chunks == ["Cited ", "answer."]
    assert created["client"]["api_key"] == "test-key-not-real"
    assert created["client"]["default_headers"]["anthropic-version"] == "2023-06-01"
    assert request["model"] == "claude-haiku-4-5-20251001"
    assert request["max_tokens"] == 64
    assert request["extra_body"] == {"temperature": 0.0}
    assert request["messages"] == [
        {"role": "user", "content": "CTX=Context text\nQ=Question text\nA="}
    ]


def test_stream_with_openai_and_xai_yields_text_deltas(monkeypatch) -> None:
    created: list[_FakeOpenAI] = []

    def _client(**kwargs):
        fake = _FakeOpenAI(**kwargs)
        created.append(fake)
        return fake

    monkeypatch.setattr(rag.providers.openai, "OpenAI", _client)
    monkeypatch.setattr(rag.providers, "load_rag_prompt", lambda: "CTX={context}\nQ={question}\nA=")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    monkeypatch.setenv("XAI_API_KEY", "xai-test-key")

    openai_chunks = list(
        rag._stream_with_openai("Context text", "Question text", settings=_SAMPLE_SETTINGS)
    )
    xai_chunks = list(
        rag._stream_with_xai("Context text", "Question text", settings=_SAMPLE_SETTINGS)
    )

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
    assert created[1].init_kwargs["base_url"] == rag.XAI_BASE_URL
    assert created[1].requests[0]["model"] == "grok-4.7"
    assert created[1].requests[0]["messages"] == [{"role": "user", "content": prompt}]


def test_do_sample_sends_configured_temperature(monkeypatch) -> None:
    """When sampling is on, the configured temperature is the one on the wire."""
    sampling = {**_SAMPLE_SETTINGS, "do_sample": True, "temperature": 0.55}
    anthropic_seen: dict = {}
    openai_seen: list[_FakeOpenAI] = []

    def _anthropic_client(**kwargs):
        fake = _FakeAnthropic(**kwargs)
        anthropic_seen["messages"] = fake.messages
        return fake

    def _openai_client(**kwargs):
        fake = _FakeOpenAI(**kwargs)
        openai_seen.append(fake)
        return fake

    monkeypatch.setattr(rag.providers.anthropic, "Anthropic", _anthropic_client)
    monkeypatch.setattr(rag.providers.openai, "OpenAI", _openai_client)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")
    monkeypatch.setenv("XAI_API_KEY", "xai-test-key")

    rag._generate_with_anthropic("ctx", "q", settings=sampling)
    rag._generate_with_openai("ctx", "q", settings=sampling)
    rag._generate_with_xai("ctx", "q", settings=sampling)

    assert anthropic_seen["messages"]._created["request"]["extra_body"] == {"temperature": 0.55}
    assert openai_seen[0].requests[0]["temperature"] == 0.55
    assert openai_seen[1].requests[0]["temperature"] == 0.55
    assert openai_seen[1].init_kwargs["base_url"] == rag.XAI_BASE_URL


def test_generate_answer_stream_anthropic_env(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    def _fake_stream(context: str, query: str, settings=None):
        yield "chunk-a"
        yield "chunk-b"

    monkeypatch.setattr(rag.providers, "_stream_with_anthropic", _fake_stream)

    chunks = list(
        rag.generate_answer_stream(
            context="Clause text",
            query="What applies?",
            dummy_mode=True,
        )
    )
    assert chunks == ["chunk-a", "chunk-b"]


def test_anthropic_provider_stream_falls_back_to_generate(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    def _failing_stream(context: str, query: str, settings=None):
        raise ConnectionError("stream broken")
        yield  # pragma: no cover — make this a generator

    monkeypatch.setattr(rag.providers, "_stream_with_anthropic", _failing_stream)
    monkeypatch.setattr(
        rag.providers,
        "_generate_with_anthropic",
        lambda context, query, settings=None: "fallback full answer",
    )

    provider = rag.AnthropicLLMProvider(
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
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-key")

    def _failing_stream(context: str, query: str, settings=None):
        raise TimeoutError("stream timed out")
        yield  # pragma: no cover

    monkeypatch.setattr(rag.providers, "_stream_with_openai", _failing_stream)
    monkeypatch.setattr(
        rag.providers,
        "_generate_with_openai",
        lambda context, query, settings=None: "non-stream answer",
    )

    chunks = list(
        rag.generate_answer_stream(
            context="Clause text",
            query="What applies?",
            dummy_mode=True,
        )
    )
    assert chunks == ["non-stream answer"]
