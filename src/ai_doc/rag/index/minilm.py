"""Real embeddings from a local sentence-transformers model.

Story: wrap SentenceTransformer with the same settings the index already used.
Steps: load the model once, encode documents or one query, return plain lists.
Downstream: embeddings_for uses this when stub embeddings are off.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@dataclass(frozen=True)
class SentenceTransformerEmbeddings:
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
