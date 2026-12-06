"""Thin FastAPI /health and /chat contract tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ai_doc.api.app import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture(autouse=True)
def _clear_llm_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def test_health_returns_ok(client: TestClient) -> None:
    # Given the API is up.
    # When a client calls health.
    # Then the body says the service is ok.
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "ai-doc-api"}


def test_chat_returns_a_placeholder_when_the_generator_is_a_stub(client: TestClient) -> None:
    # Given chat is called with the stub generator.
    # When the query and context are present.
    # Then the answer is the placeholder and no session id is invented.
    response = client.post(
        "/chat",
        json={
            "query": "What is the notice period?",
            "context": "Section A says notice period is 30 days.",
            "dummy_mode": True,
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["provider"] == "dummy"
    assert "no AI model is running here" in payload["answer"]
    assert payload["session_id"] is None


def test_chat_returns_the_same_session_id(client: TestClient) -> None:
    # Given the client sends a session id.
    # When chat answers.
    # Then the response carries that same id.
    response = client.post(
        "/chat",
        json={
            "query": "Hello?",
            "context": "Some context for grounding.",
            "session_id": "sess-1",
            "dummy_mode": True,
        },
    )
    assert response.status_code == 200
    assert response.json()["session_id"] == "sess-1"


def test_chat_rejects_the_query_when_it_is_empty(client: TestClient) -> None:
    # Given the query is empty.
    # When the client posts it.
    # Then the API rejects the body.
    response = client.post(
        "/chat",
        json={"query": "", "context": "Some context", "dummy_mode": True},
    )
    assert response.status_code == 422


def test_chat_uses_the_provider_from_the_environment(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given the environment selects the stub provider.
    # When chat is called without dummy mode.
    # Then the response still comes from that provider.
    monkeypatch.setenv("LLM_PROVIDER", "dummy")
    response = client.post(
        "/chat",
        json={
            "query": "What applies?",
            "context": "Clause text",
            "dummy_mode": False,
        },
    )
    assert response.status_code == 200
    assert response.json()["provider"] == "dummy"


def test_openapi_document_lists_health_and_chat(client: TestClient) -> None:
    # Given the API publishes its schema.
    # When a client reads the OpenAPI document.
    # Then health and chat are both listed.
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    assert "/health" in paths
    assert "/chat" in paths
