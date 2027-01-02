"""Read the API key for the selected hosted provider.

Story: a missing key raises before any request is sent.
Steps: look up the env name, read the key, raise a clear operator error when it is empty.
Downstream: hosted clients call require_api_key before they open.
"""

from __future__ import annotations

import os

PROVIDER_API_KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "xai": "XAI_API_KEY",
}


def require_api_key(provider: str) -> str:
    """Return the selected provider's API key or raise a clear operator error."""
    env_name = PROVIDER_API_KEYS[provider]
    key = (os.getenv(env_name) or "").strip()
    if not key:
        raise RuntimeError(
            f"{env_name} is not set. Add it to your local .env "
            f"(never commit the key). Required when LLM_PROVIDER={provider}."
        )
    return key
