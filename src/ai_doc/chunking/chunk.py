"""Chunk type: our frozen dataclass for document chunks, replacing LangChain Document.

Story: step 2 of #294 removes the dependency on langchain_core.documents.Document
by using our own type. The text splitter still returns LangChain Documents, so
conversion happens at the boundary in chunk.py.

Steps: define Chunk with page_content and metadata, provide conversion helpers.
Downstream: the rest of the codebase uses Chunk, with the same field names for
minimal diff size. Later steps will rename fields and remove the splitter.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

# Fingerprint length for stable document identity across retrieval stages.
_KEY_FINGERPRINT_CHARS = 300


@dataclass(frozen=True)
class Chunk:
    """A frozen chunk of document text with metadata.

    Story: replaces langchain_core.documents.Document in step 2 of #294.
    Steps: frozen dataclass with page_content and metadata fields.
    Downstream: used throughout the codebase for retrieval and citation.

    Note: the dataclass is frozen, so page_content and metadata cannot be
    replaced. The metadata dict itself stays mutable. Callers that tag a
    section or a similarity score write keys on that dict in place. Chunks
    are not used as dict keys or set members, because a dict is not hashable.
    """

    page_content: str
    metadata: dict[str, Any]  # pyright: ignore[reportExplicitAny]

    @property
    def key(self) -> tuple[str | int, str | int, str]:
        """Stable key for merging dense and sparse retrieval results."""
        stable_fingerprint = hashlib.blake2b(
            self.page_content[:_KEY_FINGERPRINT_CHARS].encode("utf-8", errors="ignore"),
            digest_size=12,
        ).hexdigest()
        return (
            self.metadata.get("page", "N/A"),
            self.metadata.get("start_index", "N/A"),
            stable_fingerprint,
        )
