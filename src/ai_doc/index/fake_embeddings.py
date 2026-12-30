"""Deterministic test stub with the same dimension as the real model.

Story: tests need a stable vector of size 384 without loading MiniLM.
Steps: hash the text, fill the vector, then normalize to unit length.
Downstream: embeddings_for uses this when USE_STUB_EMBEDDINGS is on.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class DeterministicFakeEmbeddings:
    """Deterministic test stub with the same dimension as the real model.

    Story
    -----
    Replace LangChain's FakeEmbeddings (size=32) with a stub that matches
    all-MiniLM-L6-v2 (size=384). Deterministic so tests stay reproducible.

    Steps
    -----
    - Dimension 384 (same as all-MiniLM-L6-v2)
    - Deterministic: hash the text and derive a fixed vector
    - Unit norm (like the real model's Normalize module)

    Downstream
    ----------
    Used by `index.py:embeddings_for()` when `USE_STUB_EMBEDDINGS=1`.
    """

    size: int = 384

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Return deterministic embeddings for a list of texts.

        Story
        -----
        Each text gets a unique but stable vector: hash the text, then build
        a simple repeating pattern from the hash bytes, normalized to unit length.

        Steps
        -----
        1. For each text, compute SHA256 hash
        2. Build a vector by repeating hash bytes, scaled to [-1, 1]
        3. Normalize to unit length
        4. Return list[list[float]]

        Downstream
        ----------
        Called by test code that sets USE_STUB_EMBEDDINGS=1.
        """
        return [self._hash_to_vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Return one deterministic embedding for a query string.

        Story
        -----
        Same logic as embed_documents([text])[0].

        Steps
        -----
        1. Hash and vectorize
        2. Return list[float]

        Downstream
        ----------
        Called by FAISS in test code.
        """
        return self._hash_to_vector(text)

    def _hash_to_vector(self, text: str) -> list[float]:
        """Build a deterministic unit vector from text's SHA256 hash.

        Story
        -----
        1. Hash the text to get 32 bytes
        2. Repeat those bytes to fill `size` dimensions
        3. Scale from [0, 255] to [-1, 1]
        4. Normalize to unit length

        Steps
        -----
        1. SHA256(text) -> 32 bytes
        2. Repeat to size (384)
        3. Scale and normalize

        Downstream
        ----------
        Helper for embed_documents and embed_query.
        """
        # Step 1: Hash the text.
        hash_bytes = hashlib.sha256(text.encode("utf-8")).digest()
        # Step 2: Repeat hash bytes to fill size dimensions.
        raw = [hash_bytes[i % len(hash_bytes)] for i in range(self.size)]
        # Step 3: Scale from [0, 255] to [-1, 1].
        scaled = [(b / 127.5) - 1.0 for b in raw]
        # Step 4: Normalize to unit length.
        import math

        norm = math.sqrt(sum(x * x for x in scaled))
        if norm < 1e-9:
            # Avoid division by zero (never happens with SHA256, but be safe).
            return [0.0] * self.size
        return [x / norm for x in scaled]
