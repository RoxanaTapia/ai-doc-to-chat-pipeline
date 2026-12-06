"""Chunk type: a frozen dataclass for one piece of document text.

Story: retrieval and the demo pass the text and its metadata together.
Steps: define Chunk with page_content and metadata.
Downstream: the rest of the codebase uses Chunk. The metadata dict stays
mutable so a caller can write a section tag or a score in place.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Chunk:
    """A frozen chunk of document text with metadata.

    Story: one piece of a page, with the page number and any section tag.
    Steps: frozen dataclass with page_content and metadata fields.
    Downstream: retrieval, citation, and the demo read these fields.

    Note: the dataclass is frozen, so page_content and metadata cannot be
    replaced. The metadata dict itself stays mutable. Callers that tag a
    section or a similarity score write keys on that dict in place. Chunks
    are not used as dict keys or set members, because a dict is not hashable.
    """

    page_content: str
    metadata: dict[str, Any]  # pyright: ignore[reportExplicitAny]
