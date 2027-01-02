"""Fixed placeholder answer when no hosted model is called."""

from __future__ import annotations

from collections.abc import Iterator

DUMMY_UI_RESPONSE = (
    "This is a UI demo — no AI model is running here.\n\n"
    "Upload and search work, but answers are not generated on this host.\n\n"
    "For real grounded answers on your documents, request access to the "
    "[live pilot](https://ai-doc-pilot.roxanatapia.dev)."
)


def dummy_response() -> str:
    """Placeholder text for UI / test dummy mode (no hosted LLM)."""
    return DUMMY_UI_RESPONSE


class DummyLLMProvider:
    """UI-demo generator: fixed placeholder, no model calls."""

    def generate(self, context: str, query: str) -> str:
        return dummy_response()

    def stream(self, context: str, query: str) -> Iterator[str]:
        yield dummy_response()
