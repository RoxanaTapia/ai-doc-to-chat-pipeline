"""Phase A, setup: load the demo settings once from configs/config.yaml and the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from ai_doc.rag import load_generation_config
from ai_doc.rag.config import (
    RetrievalConfig,
    RetrievalSettings,
    load_retrieval_settings,
    load_yaml_config,
)

# Paths. apps/demo/setup/settings.py: the repo root is three folders up.
APP_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = APP_ROOT / "configs" / "config.yaml"
GITHUB_REPO_URL = "https://github.com/RoxanaTapia/ai-doc-to-chat-pipeline"

# Limits.
MAX_CHAT_MESSAGES = 40
DEFAULT_ASK_TIMEOUT_S = 90.0
MIN_ASK_TIMEOUT_S = 1.0


@dataclass(frozen=True)
class DemoSettings:
    """Frozen product knobs the Streamlit page reads once per process."""

    # Chunking and embeddings.
    chunk_size: int
    chunk_overlap: int
    split_on_legal_headers: bool
    embedding_model: str
    # Retrieval.
    retrieval_config: RetrievalConfig
    retrieval_strategy_default: str
    reranker_enabled_default: bool
    reranker_model_name: str
    section_hard_context_filter: bool
    section_context_min_chunks: int
    dedupe_similar_chunks: bool
    context_sufficiency_guard: bool
    # Limits and source display.
    sources_display_max: int
    source_preview_chars: int
    ask_timeout_seconds: float
    # Paths.
    github_url: str


def read_ask_timeout_seconds() -> float:
    """Wall-clock cap for one look-up; matches generation.timeout_seconds."""
    try:
        configured = load_generation_config().get("timeout_seconds", DEFAULT_ASK_TIMEOUT_S)
        return max(MIN_ASK_TIMEOUT_S, float(configured))
    except (FileNotFoundError, OSError, yaml.YAMLError, TypeError, ValueError, KeyError):
        return DEFAULT_ASK_TIMEOUT_S


@lru_cache(maxsize=1)
def load_demo_settings() -> DemoSettings:
    """Read chunking, retrieval, and UI knobs once for the demo page.

    Story: the page reads one frozen settings object for the whole process.
    Steps: confirm the config file, read yaml, then build the settings.
    Downstream: setup, the document, and the tour all take this object.
    """
    # Step 1: the config file must be on disk.
    _require_config()
    # Step 2: yaml, retrieval, and the UI block.
    raw, retrieval, ui_cfg = _read_yaml()
    # Step 3: one frozen settings object.
    return _build_settings(raw, retrieval, ui_cfg)


def _require_config() -> None:
    """Stop with the same missing-file error the page already shows."""
    if CONFIG_PATH.exists():
        return
    raise FileNotFoundError(
        f"Missing config file at {CONFIG_PATH}. Create it with chunking and embeddings settings."
    )


def _read_yaml() -> tuple[dict, RetrievalSettings, dict]:
    """The raw yaml, the retrieval block, and the UI block."""
    raw = load_yaml_config()
    retrieval = load_retrieval_settings()
    ui_cfg = (raw.get("rag", {}) or {}).get("ui", {}) or {}
    return raw, retrieval, ui_cfg


def _build_settings(raw: dict, retrieval: RetrievalSettings, ui_cfg: dict) -> DemoSettings:
    """Copy yaml and retrieval knobs onto one frozen object. Same defaults as before."""
    return DemoSettings(
        chunk_size=int(raw["chunking"]["chunk_size"]),
        chunk_overlap=int(raw["chunking"]["chunk_overlap"]),
        split_on_legal_headers=bool(raw["chunking"].get("split_on_legal_headers", True)),
        embedding_model=str(raw["embeddings"]["model_name"]),
        retrieval_config=retrieval.config,
        retrieval_strategy_default=retrieval.strategy,
        reranker_enabled_default=retrieval.reranker_enabled,
        reranker_model_name=retrieval.reranker_model_name,
        section_hard_context_filter=retrieval.hard_context_filter,
        section_context_min_chunks=retrieval.context_min_chunks,
        dedupe_similar_chunks=retrieval.config.dedupe_similar_chunks,
        context_sufficiency_guard=retrieval.context_sufficiency_guard,
        sources_display_max=int(ui_cfg.get("sources_display_max", 3)),
        source_preview_chars=int(ui_cfg.get("source_preview_chars", 280)),
        ask_timeout_seconds=read_ask_timeout_seconds(),
        github_url=GITHUB_REPO_URL,
    )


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
