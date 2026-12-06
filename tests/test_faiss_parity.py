"""Verify our FAISS store matches langchain-community behavior.

Story: our vector_store module must return the same docs, order, and scores
as langchain-community FAISS. This test locks that parity.
Steps: build both stores on sample chunks, search with test questions, assert identical results.
Downstream: when langchain-community is gone, the comparison skips but the new store still works.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ai_doc.rag.index import embeddings_for, index_settings, sample_index_for  # noqa: E402
from ai_doc.rag.vector_store import build as build_vector_store  # noqa: E402


def _extract_chunks_from_sample():
    """Load the sample NDA chunks from the cached index."""
    model_name, chunk_size, chunk_overlap, header_split = index_settings()
    bundle = sample_index_for(model_name, chunk_size, chunk_overlap, header_split)
    return bundle["chunks"], model_name


def _search_both_stores(old_store, new_store, query: str, k: int):
    """Search both stores and return their results for comparison."""
    old_results = old_store.similarity_search_with_score(query, k=k)
    new_results = new_store.similarity_search_with_score(query, k=k)
    return old_results, new_results


def _assert_results_match(old_results, new_results, query: str):
    """Assert that old and new results are identical in docs, order, and scores."""
    assert len(old_results) == len(new_results), (
        f"Result count mismatch for '{query}': old={len(old_results)}, new={len(new_results)}"
    )

    for idx, (old_pair, new_pair) in enumerate(zip(old_results, new_results)):
        old_doc, old_score = old_pair
        new_doc, new_score = new_pair

        # Check document content and metadata match.
        assert old_doc.page_content == new_doc.page_content, (
            f"Doc {idx} content mismatch for '{query}': "
            f"old={old_doc.page_content[:50]!r}, new={new_doc.page_content[:50]!r}"
        )
        assert old_doc.metadata == new_doc.metadata, (
            f"Doc {idx} metadata mismatch for '{query}': "
            f"old={old_doc.metadata}, new={new_doc.metadata}"
        )

        # Check L2 distance scores match (with small floating-point tolerance).
        assert abs(old_score - new_score) < 1e-5, (
            f"Doc {idx} score mismatch for '{query}': old={old_score:.6f}, new={new_score:.6f}"
        )


@pytest.mark.parametrize(
    "query",
    [
        "What is Confidential Information?",
        "What are the obligations of the Receiving Party?",
        "What law governs this agreement?",
        "Define the term Disclosing Party",
        "What happens if confidentiality is breached?",
    ],
)
def test_faiss_parity_with_langchain_community(query: str):
    """Verify our FAISS store returns identical results to langchain-community.

    Story: build both stores on sample NDA chunks, search with common questions,
    assert same docs, order, and L2 scores.
    Steps: 0 skip for stub and missing langchain_community, 1 load chunks,
    2 build both stores from SAME embeddings, 3 search both, 4 assert match.
    Downstream: skips when langchain_community is gone or when using stubs.
    """
    # Step 0a: skip if stub embeddings are enabled (they're non-deterministic).
    import os

    if os.getenv("USE_STUB_EMBEDDINGS", "").strip().lower() in {"1", "true", "yes", "on"}:
        pytest.skip("Stub embeddings are non-deterministic; parity test requires real model")

    # Step 0b: skip if langchain_community is not installed (after removal).
    try:
        from langchain_community.vectorstores import FAISS
    except ImportError:
        pytest.skip("langchain_community not installed; parity test skipped")

    # Step 1: load sample NDA chunks and embeddings.
    chunks, model_name = _extract_chunks_from_sample()
    embeddings = embeddings_for(model_name)

    # Step 2: embed all chunks ONCE, then build both stores from the same vectors.
    # This ensures we're comparing FAISS behavior, not embeddings randomness.
    texts = [doc.page_content for doc in chunks]
    chunk_embeddings = embeddings.embed_documents(texts)

    # Build old LangChain store by passing pre-computed embeddings.
    import faiss
    import numpy as np

    embedding_matrix = np.array(chunk_embeddings, dtype=np.float32)
    dimension = embedding_matrix.shape[1]
    old_index = faiss.IndexFlatL2(dimension)
    old_index.add(embedding_matrix)

    # Build the old store from the same vectors.
    from uuid import uuid4

    from langchain_core.docstore.in_memory import InMemoryDocstore

    index_to_id = {i: str(uuid4()) for i in range(len(chunks))}
    id_to_doc = {index_to_id[i]: chunks[i] for i in range(len(chunks))}
    old_store = FAISS(
        embedding_function=embeddings,
        index=old_index,
        docstore=InMemoryDocstore(id_to_doc),
        index_to_docstore_id=index_to_id,
    )

    # Build new custom store from the same pre-computed embeddings.
    new_index = faiss.IndexFlatL2(dimension)
    new_index.add(embedding_matrix)
    from ai_doc.rag.vector_store import FaissVectorStore

    new_store = FaissVectorStore(index=new_index, chunks=list(chunks), embeddings=embeddings)

    # Step 3: search both stores with the same query.
    k = 5
    old_results, new_results = _search_both_stores(old_store, new_store, query, k)

    # Step 4: assert results are identical.
    _assert_results_match(old_results, new_results, query)


def test_new_faiss_store_works_without_langchain_community():
    """Verify our FAISS store works standalone, even if langchain_community is gone.

    Story: after removal, the new store must still build, search, and return results.
    Steps: 1 load chunks, 2 build store, 3 search, 4 assert results shape and content.
    Downstream: CI runs this after langchain-community is uninstalled.
    """
    # Step 1: load sample NDA chunks and embeddings.
    chunks, model_name = _extract_chunks_from_sample()
    embeddings = embeddings_for(model_name)

    # Step 2: build new custom store.
    store = build_vector_store(chunks, embeddings=embeddings)

    # Step 3: search with a test query.
    query = "What is Confidential Information?"
    k = 3
    results = store.similarity_search_with_score(query, k=k)

    # Step 4: assert results have the expected shape and content.
    assert len(results) == k, f"Expected {k} results, got {len(results)}"
    for doc, score in results:
        assert isinstance(doc, Document), f"Expected Document, got {type(doc)}"
        assert isinstance(score, float), f"Expected float score, got {type(score)}"
        assert score >= 0.0, f"L2 distance score should be non-negative, got {score}"
        assert doc.page_content, "Document content should not be empty"
        assert "page" in doc.metadata, "Document metadata should have 'page' field"


def test_new_faiss_store_raises_on_empty_chunks():
    """Verify our FAISS store raises ValueError on empty chunk list.

    Story: building an index from no chunks is a usage error; fail fast.
    Steps: 1 get embeddings, 2 try to build from empty list, 3 assert ValueError.
    Downstream: index.py and callers rely on this error handling.
    """
    model_name, _chunk_size, _chunk_overlap, _header_split = index_settings()
    embeddings = embeddings_for(model_name)

    with pytest.raises(ValueError, match="Cannot build FAISS index from empty chunk list"):
        build_vector_store([], embeddings=embeddings)
