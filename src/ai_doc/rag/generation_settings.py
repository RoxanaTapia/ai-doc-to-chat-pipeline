"""Load generation settings with optional env overrides.

Story: env wins when set. YAML documents the hosted default.
Steps: read YAML, then apply LLM_* overrides.
Downstream: hosted providers read these settings for each call.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Any

from ai_doc.rag.yaml_config import load_yaml_config

logger = logging.getLogger("ai_doc.rag.config")

# Fast hosted defaults. Override with ANTHROPIC_MODEL, OPENAI_MODEL, or XAI_MODEL.
DEFAULT_ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_XAI_MODEL = "grok-4.7"
# xAI's OpenAI-compatible chat endpoint. The key is XAI_API_KEY, not OPENAI_API_KEY.
XAI_BASE_URL = "https://api.x.ai/v1"
DEFAULT_LLM_PROVIDER = "anthropic"


@lru_cache(maxsize=1)
def load_generation_config() -> dict[str, Any]:
    """Load generation config with optional env overrides."""
    config = load_yaml_config()
    generation = (config.get("rag", {}) or {}).get("generation", {}) or {}

    def _env_text(name: str) -> str | None:
        """Return stripped env var text, treating empty values as unset."""
        raw = os.getenv(name)
        if raw is None:
            return None
        normalized = raw.strip()
        return normalized if normalized else None

    def _env_bool(name: str, default: bool) -> bool:
        raw = _env_text(name)
        if raw is None:
            return default
        return raw.lower() in {"1", "true", "yes", "on"}

    def _env_float(name: str, default: float) -> float:
        raw = _env_text(name)
        if raw is None:
            return float(default)
        try:
            return float(raw)
        except ValueError:
            logger.warning("Invalid %s=%r; using default %s", name, raw, default)
            return float(default)

    def _env_int(name: str, default: int) -> int:
        raw = _env_text(name)
        if raw is None:
            return int(default)
        try:
            return int(raw)
        except ValueError:
            logger.warning("Invalid %s=%r; using default %s", name, raw, default)
            return int(default)

    # Env wins when set. YAML `provider` documents the hosted default.
    # Runtime selection still lives in resolve_llm_provider_name (dummy mode
    # applies only when LLM_PROVIDER is empty).
    yaml_provider = str(generation.get("provider", "") or "").strip().lower()
    env_provider = _env_text("LLM_PROVIDER")

    def _model(env_name: str, yaml_key: str, default: str) -> str:
        return _env_text(env_name) or str(generation.get(yaml_key) or default)

    return {
        "provider": (env_provider or yaml_provider or DEFAULT_LLM_PROVIDER).lower(),
        "anthropic_model": _model("ANTHROPIC_MODEL", "anthropic_model", DEFAULT_ANTHROPIC_MODEL),
        "openai_model": _model("OPENAI_MODEL", "openai_model", DEFAULT_OPENAI_MODEL),
        "xai_model": _model("XAI_MODEL", "xai_model", DEFAULT_XAI_MODEL),
        "temperature": _env_float("LLM_TEMPERATURE", float(generation.get("temperature", 0.3))),
        "top_p": _env_float("LLM_TOP_P", float(generation.get("top_p", 0.9))),
        "max_new_tokens": _env_int(
            "LLM_MAX_NEW_TOKENS",
            int(generation.get("max_new_tokens", 256)),
        ),
        "do_sample": _env_bool("LLM_DO_SAMPLE", bool(generation.get("do_sample", False))),
        "timeout_seconds": _env_int(
            "LLM_TIMEOUT_SECONDS",
            int(generation.get("timeout_seconds", 90)),
        ),
    }
