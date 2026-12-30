"""Setup: every environment variable the demo reads, with the same names and defaults."""

from __future__ import annotations

import os

ALLOW_UPLOAD_ENV = "DEMO_ALLOW_UPLOAD"
UPLOAD_MAX_MB_ENV = "DEMO_UPLOAD_MAX_MB"
DEFAULT_UPLOAD_MAX_MB = 10
VISITOR_HOURLY_CAP_ENV = "DEMO_VISITOR_HOURLY_CAP"
DAILY_CAP_ENV = "DEMO_DAILY_CAP"
USAGE_STORE_ENV = "DEMO_USAGE_STORE"
DEFAULT_VISITOR_HOURLY_CAP = 20
DEFAULT_DAILY_CAP = 200
BOOKING_URL_ENV = "DEMO_BOOKING_URL"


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


def dummy_generator_only() -> bool:
    """True when USE_DUMMY_GENERATOR is on. Empty stays off."""
    return env_bool("USE_DUMMY_GENERATOR", False)


def visitor_uploads_enabled() -> bool:
    """True only when DEMO_ALLOW_UPLOAD is turned on. Empty stays off."""
    return env_bool(ALLOW_UPLOAD_ENV, False)


def upload_max_mb() -> int:
    """Largest PDF a visitor may send, in megabytes. Empty or bad keeps 10."""
    return env_int(UPLOAD_MAX_MB_ENV, DEFAULT_UPLOAD_MAX_MB)


def visitor_hourly_cap() -> int:
    """Model calls one visitor may make in an hour. Empty uses 20."""
    return env_int(VISITOR_HOURLY_CAP_ENV, DEFAULT_VISITOR_HOURLY_CAP)


def daily_cap() -> int:
    """Model calls the whole demo may make in one UTC day. Empty uses 200."""
    return env_int(DAILY_CAP_ENV, DEFAULT_DAILY_CAP)


def usage_store_setting() -> str:
    """DEMO_USAGE_STORE, stripped. Empty means the caller picks the default path."""
    return (os.getenv(USAGE_STORE_ENV) or "").strip()


def booking_url_setting() -> str:
    """DEMO_BOOKING_URL, stripped. Empty hides the booking line."""
    return (os.getenv(BOOKING_URL_ENV) or "").strip()


def stub_llm_on() -> bool:
    """True only when DEMO_STUB_LLM is exactly 1."""
    return os.getenv("DEMO_STUB_LLM") == "1"


def hold_wait_on() -> bool:
    """True only when DEMO_HOLD_WAIT is exactly 1."""
    return os.getenv("DEMO_HOLD_WAIT") == "1"


def storyboard_capture_on() -> bool:
    """True when DEMO_CAPTURE_STORYBOARD is on. Empty stays off."""
    return env_bool("DEMO_CAPTURE_STORYBOARD", False)
