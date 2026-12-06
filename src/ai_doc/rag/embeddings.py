"""Text embeddings without LangChain dependencies.

Story
-----
Issue #294 step 1: embed text with sentence-transformers directly, no LangChain.
The frozen dataclass wraps `SentenceTransformer` and satisfies the LangChain
Embeddings interface FAISS requires. Match LangChain exactly so vectors stay
identical and no index rebuild is needed.

Steps
-----
1. `SentenceTransformerEmbeddings`: real model, same settings as HuggingFaceEmbeddings
2. `DeterministicFakeEmbeddings`: test stub, same dimension and behavior
3. Both inherit from `langchain_core.embeddings.Embeddings` for FAISS compatibility

Downstream
----------
Called by `index.py:embeddings_for()` instead of langchain-huggingface. The Document
type, text splitter, and chat providers stay LangChain until later PRs.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from langchain_core.embeddings import Embeddings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@dataclass(frozen=True)
class SentenceTransformerEmbeddings(Embeddings):
    """Real embeddings from a local sentence-transformers model.

    Story
    -----
    Wraps `SentenceTransformer` with the exact settings LangChain used:
    - model_name: all-MiniLM-L6-v2 (config default)
    - normalize_embeddings: ignored (the model's Normalize module always normalizes)
    - encode_kwargs: {} (defaults)
    - convert_to_numpy: True, then .tolist() for a plain Python list

    Steps
    -----
    - Load the model once at construction (frozen, so construction is rare)
    - embed_documents: encode a list of texts
    - embed_query: encode one text (same as embed_documents([text])[0])

    Downstream
    ----------
    Used by `index.py:embeddings_for()` when `USE_STUB_EMBEDDINGS` is off.
    """

    model_name: str

    def __post_init__(self) -> None:
        """Load the sentence-transformers model on first use."""
        # Step 1: Import sentence_transformers (lazy to keep test imports fast).
        from sentence_transformers import SentenceTransformer

        # Step 2: Load the model. The object goes into __dict__ since frozen=True
        #         prevents normal attribute assignment, but __dict__ writes work.
        model: SentenceTransformer = SentenceTransformer(self.model_name)
        object.__setattr__(self, "_model", model)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Return embeddings for a list of texts.

        Story
        -----
        Match LangChain's `HuggingFaceEmbeddings.embed_documents()` exactly:
        - encode as numpy arrays
        - normalize_embeddings is ignored (the model already normalizes)
        - convert to Python lists for JSON / FAISS compatibility

        Steps
        -----
        1. Call model.encode(texts, convert_to_numpy=True)
        2. Convert each row to a list[float]

        Downstream
        ----------
        Called by `build_faiss_index()` for each chunk batch.
        """
        # Step 1: Encode all texts at once (batch encoding is faster).
        # Access via getattr to satisfy basedpyright (set in __post_init__).
        model = getattr(self, "_model")
        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=False,  # model normalizes anyway
        )
        # Step 2: Convert to list[list[float]].
        return [emb.tolist() for emb in embeddings]

    def embed_query(self, text: str) -> list[float]:
        """Return one embedding for a query string.

        Story
        -----
        Match LangChain's `HuggingFaceEmbeddings.embed_query()`: same as
        embed_documents([text])[0].

        Steps
        -----
        1. Encode the single text
        2. Return as list[float]

        Downstream
        ----------
        Called by FAISS similarity_search_with_score when the user asks a question.
        """
        # Step 1: Encode one text.
        # Access via getattr to satisfy basedpyright (set in __post_init__).
        model = getattr(self, "_model")
        embedding = model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=False,  # model normalizes anyway
        )
        # Step 2: Return as list[float].
        return embedding.tolist()


@dataclass(frozen=True)
class DeterministicFakeEmbeddings(Embeddings):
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
