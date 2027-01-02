"""Setup: load DemoSettings once from configs/config.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from ai_doc.generation_settings import load_generation_config
from ai_doc.retrieve import RetrieveSettings, load_retrieve_settings
from ai_doc.yaml_config import load_yaml_config

# Paths. apps/demo/setup/settings.py: the repo root is three folders up.
APP_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = APP_ROOT / "configs" / "config.yaml"
DEFAULT_ASK_TIMEOUT_S = 90.0
MIN_ASK_TIMEOUT_S = 1.0


@dataclass(frozen=True)
class IndexSettings:
    """How the PDF is cut and embedded. The indexer and sample cache read this."""

    chunk_size: int  # characters in one chunk
    chunk_overlap: int  # shared characters between neighboring chunks
    split_on_legal_headers: bool  # split at numbered or title-style clause headers
    embedding_model: str  # local embedding model that builds the FAISS index


@dataclass(frozen=True)
class SourcesSettings:
    """How the Sources panel shows results. The answer cards read this."""

    display_max: int  # how many sources the panel lists
    preview_chars: int  # how much of each source quote is shown


@dataclass(frozen=True)
class GenerateSettings:
    """Context guard and the look-up wall-clock cap. Generate and the ask clock read this."""

    context_guard: bool  # skip the model when the retrieved context cannot answer
    timeout_seconds: float  # seconds before a look-up stops


@dataclass(frozen=True)
class DemoSettings:
    """Frozen product knobs the Streamlit page reads once per process."""

    index: IndexSettings  # chunking and the embedding model
    retrieve: RetrieveSettings  # find, rank, and narrow groups for the engine
    generate: GenerateSettings  # context guard and look-up timeout
    sources: SourcesSettings  # Sources panel length


def read_ask_timeout_seconds() -> float:
    """Wall-clock cap for one look-up; matches generate.timeout_seconds."""
    try:
        configured = load_generation_config().get("timeout_seconds", DEFAULT_ASK_TIMEOUT_S)
        return max(MIN_ASK_TIMEOUT_S, float(configured))
    except (FileNotFoundError, OSError, yaml.YAMLError, TypeError, ValueError, KeyError):
        return DEFAULT_ASK_TIMEOUT_S


@lru_cache(maxsize=1)
def load_demo_settings() -> DemoSettings:
    """Read index, retrieve, generate, and sources knobs once for the demo page.

    Story: the page reads one frozen settings object for the whole process.
    Steps: confirm the config file, read yaml, then build each settings part.
    Downstream: setup, the document, and the tour all take this object.
    """
    # Step 1: the config file must be on disk.
    _require_config()
    # Step 2: yaml, retrieve groups, and the generate and sources blocks.
    raw = load_yaml_config()
    # Step 3: one frozen settings object, built from the named parts.
    return DemoSettings(
        index=_index_settings(raw),
        retrieve=load_retrieve_settings(),
        generate=_generate_settings(raw),
        sources=_sources_settings(raw),
    )


def _require_config() -> None:
    """Stop with the same missing-file error the page already shows."""
    if CONFIG_PATH.exists():
        return
    raise FileNotFoundError(f"Missing config file at {CONFIG_PATH}. Create it with index settings.")


def _index_settings(raw: dict) -> IndexSettings:
    """Chunk size, overlap, header split, and the embedding model."""
    index = raw["index"]
    return IndexSettings(
        chunk_size=int(index["chunk_size"]),
        chunk_overlap=int(index["chunk_overlap"]),
        split_on_legal_headers=bool(index.get("split_on_legal_headers", True)),
        embedding_model=str(index["embedding_model"]),
    )


def _generate_settings(raw: dict) -> GenerateSettings:
    """Context guard from YAML, and the look-up timeout with env override."""
    generate = raw.get("generate", {}) or {}
    return GenerateSettings(
        context_guard=bool(generate.get("context_guard", True)),
        timeout_seconds=read_ask_timeout_seconds(),
    )


def _sources_settings(raw: dict) -> SourcesSettings:
    """Sources panel length. Same defaults as before."""
    sources = raw.get("sources", {}) or {}
    return SourcesSettings(
        display_max=int(sources.get("display_max", 3)),
        preview_chars=int(sources.get("preview_chars", 280)),
    )
