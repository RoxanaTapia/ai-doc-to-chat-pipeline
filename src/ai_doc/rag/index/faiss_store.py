"""Local FAISS vector store without langchain-community.

Story: langchain-community is being sunset and has no maintained FAISS integration.
This module wraps faiss-cpu directly, keeping results identical to LangChain.
Steps: build embeds chunks and creates IndexFlatL2; search returns docs with L2 scores.
Downstream: index.py and retrieve.py use this in place of langchain_community.vectorstores.FAISS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import faiss
import numpy as np

from ai_doc.rag.chunking.chunk import Chunk


class Embeddings(Protocol):
    """Protocol for embeddings models with query and document embedding methods.

    Story: type the embeddings parameter without importing LangChain embeddings classes.
    Steps: define the two methods our vector store calls.
    Downstream: basedpyright checks embeddings calls without unknown type warnings.
    """

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query text into a vector."""
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document texts into vectors."""
        ...


@dataclass(frozen=True)
class FaissVectorStore:
    """FAISS index over Chunk documents with L2 distance search.

    Story: build from chunks and an embeddings model; search returns docs with scores.
    Fields: index holds the FAISS IndexFlatL2, chunks holds original docs, embeddings for query.
    Downstream: retrieve.py calls similarity_search_with_score for dense retrieval.
    """

    index: faiss.IndexFlatL2
    chunks: list[Chunk]
    embeddings: Embeddings

    def similarity_search_with_score(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """Search for the top k nearest chunks by L2 distance.

        Story: embed the query, search the index, return docs with their L2 distances.
        Steps: 1 embed query, 2 search index, 3 pair docs with distances.
        Downstream: retrieve.py uses this for meaning_search and dense_candidates.
        """
        # Step 1: embed the query with the same embeddings used at build time.
        query_embedding = self.embeddings.embed_query(query)
        query_vector = np.array([query_embedding], dtype=np.float32)

        # Step 2: search the FAISS index for top k nearest neighbors.
        # FAISS's Python wrapper accepts this short form; generated stubs show the C++ signature.
        distances, indices = self.index.search(query_vector, k)  # pyright: ignore[reportCallIssue]

        # Step 3: pair each chunk with its L2 distance score.
        results: list[tuple[Chunk, float]] = []
        for distance, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append((self.chunks[idx], float(distance)))
        return results

    def similarity_search(self, query: str, k: int = 4) -> list[Chunk]:
        """Search for the top k nearest chunks, returning only documents.

        Story: convenience wrapper for tests and callers that only need docs.
        Steps: call similarity_search_with_score, then drop the scores.
        Downstream: test_sample_warm uses this.
        """
        results_with_scores = self.similarity_search_with_score(query, k)
        return [doc for doc, _score in results_with_scores]


def build(chunks: list[Chunk], *, embeddings: Embeddings) -> FaissVectorStore:
    """Build a FAISS IndexFlatL2 from chunks using the given embeddings model.

    Story: embed all chunks, create a flat L2 index, return a frozen store.
    Steps: 1 embed texts, 2 stack vectors, 3 build IndexFlatL2, 4 freeze store.
    Downstream: index.py calls this in place of FAISS.from_documents.
    """
    if not chunks:
        raise ValueError("Cannot build FAISS index from empty chunk list")

    # Step 1: embed all chunk texts.
    texts = [doc.page_content for doc in chunks]
    chunk_embeddings = embeddings.embed_documents(texts)

    # Step 2: stack embeddings into a numpy array.
    embedding_matrix = np.array(chunk_embeddings, dtype=np.float32)
    dimension = embedding_matrix.shape[1]

    # Step 3: build a flat L2 index (same as LangChain FAISS default).
    index = faiss.IndexFlatL2(dimension)
    # FAISS's Python wrapper accepts this short form; generated stubs show the C++ signature.
    index.add(embedding_matrix)  # pyright: ignore[reportCallIssue]

    # Step 4: freeze the store with the index, chunks, and embeddings.
    return FaissVectorStore(index=index, chunks=list(chunks), embeddings=embeddings)
