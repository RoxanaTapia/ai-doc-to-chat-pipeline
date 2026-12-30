"""Hosted generator: stream when possible, otherwise fall back to generate.

Story: a missing API key raises first. A stream that fails before any chunk falls back once.
Steps: load settings, call the provider, wrap errors with the provider label.
Downstream: Anthropic, OpenAI, and xAI subclass HostedLLMProvider.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

logger = logging.getLogger("ai_doc.rag.answer.providers.base")

# ChatAnthropic set max_retries=2. ChatOpenAI left it unset, and the OpenAI
# SDK default is also 2. Pass 2 so a later SDK default cannot drift.
HOSTED_MAX_RETRIES = 2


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
        from ai_doc.rag.answer.providers import base

        settings = self._settings if self._settings is not None else base.load_generation_config()
        try:
            return self._generate_fn(context, query, settings)
        except Exception as exc:
            if isinstance(exc, RuntimeError) and self.key_env in str(exc):
                raise
            logger.exception("%s generation failed: %s", self.label, exc)
            raise RuntimeError(f"{self.label} generation unavailable: {exc}") from exc

    def stream(self, context: str, query: str) -> Iterator[str]:
        from ai_doc.rag.answer.providers import base

        settings = self._settings if self._settings is not None else base.load_generation_config()
        yield from stream_with_generate_fallback(
            lambda: self._stream_fn(context, query, settings),
            lambda: self.generate(context, query),
            label=self.label,
        )
