"""Index step: build and load the FAISS index and the BM25 index."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from pathlib import Path

import yaml
from langchain_core.documents import Document

from ai_doc.rag.chunk import chunk_pages
from ai_doc.rag.config import APP_ROOT
from ai_doc.rag.ingest import extract_pdf, page_text_counts
from ai_doc.rag.vector_store import build as build_vector_store

logger = logging.getLogger(__name__)

SAMPLE_NDA_NAME = "sample-nda.pdf"
TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_EMBEDDINGS: dict[tuple, object] = {}
_INDEXES: dict[tuple, dict] = {}


def tokenize_for_bm25(text: str) -> list[str]:
    return TOKEN_RE.findall((text or "").lower())


def build_bm25_index(chunks: list[Document]) -> tuple[object | None, str | None]:
    """Build a BM25 index for the current chunk set."""
    if not chunks:
        return None, "No chunks available for BM25 indexing."
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        return None, (
            "Hybrid retrieval requires `rank-bm25`. "
            "Install it with `pip install -r requirements.txt`."
        )
    tokenized_corpus = [tokenize_for_bm25(doc.page_content) for doc in chunks]
    return BM25Okapi(tokenized_corpus), None


def sample_nda_path() -> Path:
    """Repo path to the walkthrough NDA PDF."""
    return APP_ROOT / "docs" / "product" / SAMPLE_NDA_NAME


def _use_stub_embeddings() -> bool:
    raw = os.getenv("USE_STUB_EMBEDDINGS")
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _index_key(
    model_name: str,
    chunk_size: int,
    chunk_overlap: int,
    header_split: bool,
) -> tuple:
    return (
        model_name,
        int(chunk_size),
        int(chunk_overlap),
        bool(header_split),
        _use_stub_embeddings(),
    )


def index_settings() -> tuple[str, int, int, bool]:
    """Chunking and embedding settings the demo uses for the sample NDA."""
    from ai_doc.rag.config import load_yaml_config

    config = load_yaml_config()
    chunking = config["chunking"]
    return (
        str(config["embeddings"]["model_name"]),
        int(chunking["chunk_size"]),
        int(chunking["chunk_overlap"]),
        bool(chunking.get("split_on_legal_headers", True)),
    )


def embeddings_for(model_name: str):
    """Return the process-wide embedding model, loading it on first use."""
    key = (model_name, _use_stub_embeddings())
    cached = _EMBEDDINGS.get(key)
    if cached is not None:
        return cached
    if _use_stub_embeddings():
        from ai_doc.rag.embeddings import DeterministicFakeEmbeddings

        model = DeterministicFakeEmbeddings(size=384)
    else:
        from ai_doc.rag.embeddings import SentenceTransformerEmbeddings

        model = SentenceTransformerEmbeddings(model_name=model_name)
    _EMBEDDINGS[key] = model
    return model


def build_faiss_index(chunks: list[Document], model_name: str):
    """Build a FAISS index over these chunks with the named embedding model."""
    return build_vector_store(chunks, embeddings=embeddings_for(model_name))


def _build_sample_index(
    model_name: str,
    chunk_size: int,
    chunk_overlap: int,
    header_split: bool,
) -> dict:
    path = sample_nda_path()
    if not path.is_file():
        raise FileNotFoundError(path)
    file_bytes = path.read_bytes()
    extracted = extract_pdf(path, enable_ocr=False)
    chunks = chunk_pages(
        extracted.page_docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        split_on_legal_headers=header_split,
    )
    if not chunks:
        raise ValueError(f"No chunks in {path.name}")
    store = build_faiss_index(chunks, model_name)
    text_pages, blank_pages = page_text_counts(extracted.page_docs)
    return {
        "bytes": file_bytes,
        "chunks": chunks,
        "vector_store": store,
        "pages": len(extracted.page_docs),
        "text_pages": text_pages,
        "blank_pages": blank_pages,
        "chars": len(extracted.preview_text.strip()),
        "hash": hashlib.sha256(file_bytes).hexdigest(),
    }


def sample_index_for(
    model_name: str,
    chunk_size: int,
    chunk_overlap: int,
    header_split: bool,
) -> dict:
    """Return the sample NDA index, building it once per process and settings."""
    key = _index_key(model_name, chunk_size, chunk_overlap, header_split)
    cached = _INDEXES.get(key)
    if cached is not None:
        return cached
    bundle = _build_sample_index(model_name, chunk_size, chunk_overlap, header_split)
    _INDEXES[key] = bundle
    return bundle


def warm_sample_index() -> dict | None:
    """Build the sample index now. A failure is logged so the server can still start."""
    try:
        model_name, chunk_size, chunk_overlap, header_split = index_settings()
        return sample_index_for(model_name, chunk_size, chunk_overlap, header_split)
    except (
        OSError,
        ValueError,
        RuntimeError,
        ImportError,
        yaml.YAMLError,
        KeyError,
        TypeError,
    ):
        logger.exception("Sample NDA index was not warmed. The first session will load it.")
        return None
