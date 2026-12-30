"""Phase A, setup: load the demo settings once from configs/config.yaml and the environment."""

from __future__ import annotations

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
class DocumentSettings:
    """How the PDF is cut and embedded. The indexer, sample cache, and sidebar read this."""

    chunk_size: int  # characters in one chunk
    chunk_overlap: int  # shared characters between neighboring chunks
    split_on_legal_headers: bool  # split at numbered or title-style clause headers
    embedding_model: str  # sentence-transformers model that builds the FAISS index


@dataclass(frozen=True)
class SearchSettings:
    """How retrieval runs. The look-up pipeline and session defaults read this."""

    retrieval_config: RetrievalConfig  # first-stage pool, fusion, page cap, and dedupe
    strategy: str  # semantic or hybrid, the default before a developer changes it
    reranker_enabled: bool  # default cross-encoder flag for a developer visit
    reranker_model_name: str  # cross-encoder used when reranking is on
    hard_context_filter: bool  # keep section-matching chunks when the question names one
    context_min_chunks: int  # matches needed before the hard section filter applies
    context_guard: bool  # skip the model when the retrieved context cannot answer


@dataclass(frozen=True)
class SourcesSettings:
    """How the Sources panel shows results. The answer cards read this."""

    display_max: int  # how many sources the panel lists
    preview_chars: int  # how much of each source quote is shown


@dataclass(frozen=True)
class AskSettings:
    """Wall-clock cap for one look-up. The ask clock reads this."""

    timeout_seconds: float  # seconds before a look-up stops


@dataclass(frozen=True)
class DemoSettings:
    """Frozen product knobs the Streamlit page reads once per process."""

    document: DocumentSettings  # chunking and the embedding model
    search: SearchSettings  # retrieval strategy, reranker, and section filter
    sources: SourcesSettings  # Sources panel length
    ask: AskSettings  # look-up timeout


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
    Steps: confirm the config file, read yaml, then build each settings part.
    Downstream: setup, the document, and the tour all take this object.
    """
    # Step 1: the config file must be on disk.
    _require_config()
    # Step 2: yaml, retrieval, and the UI block.
    raw, retrieval, ui_cfg = _read_yaml()
    # Step 3: one frozen settings object, built from the named parts.
    return DemoSettings(
        document=_document_settings(raw),
        search=_search_settings(retrieval),
        sources=_sources_settings(ui_cfg),
        ask=_ask_settings(),
    )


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


def _document_settings(raw: dict) -> DocumentSettings:
    """Chunk size, overlap, header split, and the embedding model."""
    return DocumentSettings(
        chunk_size=int(raw["chunking"]["chunk_size"]),
        chunk_overlap=int(raw["chunking"]["chunk_overlap"]),
        split_on_legal_headers=bool(raw["chunking"].get("split_on_legal_headers", True)),
        embedding_model=str(raw["embeddings"]["model_name"]),
    )


def _search_settings(retrieval: RetrievalSettings) -> SearchSettings:
    """Retrieval knobs the look-up and the session defaults share."""
    return SearchSettings(
        retrieval_config=retrieval.config,
        strategy=retrieval.strategy,
        reranker_enabled=retrieval.reranker_enabled,
        reranker_model_name=retrieval.reranker_model_name,
        hard_context_filter=retrieval.hard_context_filter,
        context_min_chunks=retrieval.context_min_chunks,
        context_guard=retrieval.context_sufficiency_guard,
    )


def _sources_settings(ui_cfg: dict) -> SourcesSettings:
    """Sources panel length. Same defaults as before."""
    return SourcesSettings(
        display_max=int(ui_cfg.get("sources_display_max", 3)),
        preview_chars=int(ui_cfg.get("source_preview_chars", 280)),
    )


def _ask_settings() -> AskSettings:
    """Look-up timeout from generation.timeout_seconds."""
    return AskSettings(timeout_seconds=read_ask_timeout_seconds())
