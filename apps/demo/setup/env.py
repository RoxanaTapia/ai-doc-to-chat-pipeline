"""Phase A, setup: read boolean, integer, and presentation flags from the environment."""

from __future__ import annotations

import os


def env_bool(name: str, default: bool) -> bool:
    """Parse a boolean environment variable with a fallback default."""
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized == "":
        return default
    return normalized in {"1", "true", "yes", "on"}


def env_int(name: str, default: int) -> int:
    """Parse a non-negative integer environment variable, or return the default.

    Story: a blank or bad setting keeps the built-in limit.
    Steps: read the value, then reject blanks, words, and negatives.
    Downstream: upload size and the model-call caps use this.
    """
    raw = os.getenv(name)
    # Step 1: missing or blank keeps the default.
    if raw is None or not raw.strip():
        return default
    # Step 2: a word or a negative number keeps the default.
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    if value < 0:
        return default
    return value


def presentation_mode() -> str:
    """Return 'client' or 'developer'. Override with APP_PRESENTATION_MODE."""
    override = (os.getenv("APP_PRESENTATION_MODE") or "").strip().lower()
    if override in {"client", "developer"}:
        return override
    return "client"


def dev_toggle_allowed() -> bool:
    """Whether the sidebar shows the developer-mode toggle (opt-in only)."""
    return env_bool("APP_ALLOW_DEV_TOGGLE", False)
