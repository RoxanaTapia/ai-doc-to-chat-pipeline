"""Read generation numbers and build one hosted chat call.

Story: temperature is 0.0 when sampling is off, so answers stay deterministic.
Steps: read numbers, reject bools, then pack model, temperature, max tokens, and timeout.
Downstream: hosted providers send this ChatCall.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


def as_float(value: object) -> float:
    """Read a generation number. Bool is rejected so True does not become 1.0."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"expected a number, got {type(value).__name__}")
    return float(value)


def as_int(value: object) -> int:
    """Read a generation count. Bool is rejected so True does not become 1."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise TypeError(f"expected an integer, got {type(value).__name__}")
    return int(value)


def effective_temperature(settings: Mapping[str, object]) -> float:
    """0.0 when sampling is off, so answers stay deterministic."""
    if settings["do_sample"]:
        return as_float(settings["temperature"])
    return 0.0


@dataclass(frozen=True, kw_only=True)
class ChatCall:
    """The fields sent for one string prompt.

    Story
    -----
    ChatAnthropic and ChatOpenAI turned a plain string into a single user
    message and sent the model, temperature, and max tokens. Timeout and
    retries lived on the client. This record is that same call.

    Steps
    -----
    1. Read the model name for the selected provider
    2. Temperature is 0.0 when `do_sample` is off
    3. Max tokens and timeout come from generation settings

    Downstream
    ----------
    `_complete_anthropic`, `_stream_anthropic`, `complete_openai`, and
    `stream_openai`.
    """

    model: str
    temperature: float
    max_tokens: int
    timeout_seconds: float


def chat_call(settings: Mapping[str, object], *, model_key: str, default_model: str) -> ChatCall:
    """Build one hosted call from generation settings."""
    raw_model = settings.get(model_key)
    model = str(raw_model) if raw_model else default_model
    return ChatCall(
        model=model,
        temperature=effective_temperature(settings),
        max_tokens=as_int(settings["max_new_tokens"]),
        timeout_seconds=as_float(settings["timeout_seconds"]),
    )


def settings_or_loaded(settings: dict[str, Any] | None) -> dict[str, Any]:
    if settings is None:
        from ai_doc.generation_settings import load_generation_config

        return load_generation_config()
    return settings
