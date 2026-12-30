"""Hosted generator: stream when possible, otherwise fall back to generate.

Story: a missing API key raises first. A stream that fails before any chunk falls
back once, unless a retry cannot help (missing or bad key).
Steps: load settings, call the provider, wrap errors with the provider label.
Downstream: Anthropic, OpenAI, and xAI subclass HostedLLMProvider.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

logger = logging.getLogger(__name__)

# ChatAnthropic set max_retries=2. ChatOpenAI left it unset, and the OpenAI
# SDK default is also 2. Pass 2 so a later SDK default cannot drift.
HOSTED_MAX_RETRIES = 2

_AUTH_STATUS = {401, 403}
_AUTH_MARKERS = (
    "invalid api key",
    "incorrect api key",
    "invalid_api_key",
    "unauthorized",
    "authentication",
    "permission denied",
)


def stream_retry_can_help(exc: BaseException) -> bool:
    """True when a non-streaming retry might succeed. False for a missing or bad key."""
    message = str(exc)
    lowered = message.lower()
    if isinstance(exc, RuntimeError) and "is not set" in message and "API_KEY" in message:
        return False
    name = type(exc).__name__.lower()
    if "auth" in name or "permissiondenied" in name.replace("_", ""):
        return False
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "status", None)
    if status in _AUTH_STATUS:
        return False
    return not any(marker in lowered for marker in _AUTH_MARKERS)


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
        if not stream_retry_can_help(exc):
            logger.warning("%s streaming failed; not retrying without stream: %s", label, exc)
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
        from ai_doc.generation_settings import load_generation_config

        settings = self._settings if self._settings is not None else load_generation_config()
        try:
            return self._generate_fn(context, query, settings)
        except Exception as exc:
            if isinstance(exc, RuntimeError) and self.key_env in str(exc):
                raise
            logger.exception("%s generation failed: %s", self.label, exc)
            raise RuntimeError(f"{self.label} generation unavailable: {exc}") from exc

    def stream(self, context: str, query: str) -> Iterator[str]:
        from ai_doc.generation_settings import load_generation_config

        settings = self._settings if self._settings is not None else load_generation_config()
        yield from stream_with_generate_fallback(
            lambda: self._stream_fn(context, query, settings),
            lambda: self.generate(context, query),
            label=self.label,
        )
