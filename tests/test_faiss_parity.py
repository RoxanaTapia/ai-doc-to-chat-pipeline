"""Verify our FAISS store matches the recorded langchain-community behavior.

Story: our vector_store module must return the same docs, order, and scores
as langchain-community FAISS.from_documents did. This test locks that parity
against a fixture recorded from langchain-community 0.4.1.
Steps: build our store on sample chunks, search with recorded questions,
assert same chunks by fingerprint, same order, same L2 scores within 1e-5.
Downstream: runs in CI without langchain-community installed.
"""

from __future__ import annotations

import hashlib
import json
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


def chunk_fingerprint(chunk_text: str, page: int, start_index: int) -> str:
    """Stable fingerprint for a chunk: hash of text plus metadata.

    Story: matches the fingerprinting in make_faiss_parity_fixture.py.
    Steps: sha256 of text prefix plus page and start_index.
    Downstream: the test matches our results to the fixture by fingerprint.
    """
    prefix = chunk_text[:300].encode("utf-8", errors="ignore")
    stable = hashlib.sha256(prefix + f":{page}:{start_index}".encode()).hexdigest()[:16]
    return stable


def load_parity_fixture() -> dict:
    """Load the recorded LangChain FAISS results from the fixture file."""
    fixture_path = PROJECT_ROOT / "tests" / "fixtures" / "faiss_parity.json"
    with fixture_path.open() as f:
        return json.load(f)


def test_faiss_parity_fixture_exists():
    """Verify the parity fixture file exists and is valid JSON."""
    fixture = load_parity_fixture()
    assert "langchain_community_version" in fixture
    assert "embeddings_model" in fixture
    assert "questions" in fixture
    assert len(fixture["questions"]) > 0


@pytest.mark.parametrize(
    "question_index",
    list(range(6)),
    ids=lambda i: [
        "What is Confidential Information?",
        "What are the obligations of the Receiving Party?",
        "What law governs this agreement?",
        "How long does this agreement last?",
        "What happens if confidentiality is breached?",
        "Define the term Disclosing Party",
    ][i],
)
def test_faiss_parity_matches_fixture(question_index: int):
    """Verify our FAISS store returns the same results as the recorded fixture.

    Story: build our store on sample NDA chunks, search with a recorded question,
    assert same chunks by fingerprint, same order, same L2 scores within 1e-5.
    Steps: 1 load fixture and chunks, 2 build our store, 3 search, 4 assert match.
    Downstream: runs in CI without langchain-community installed.
    """
    # Step 1: load the fixture and sample chunks.
    fixture = load_parity_fixture()
    model_name, chunk_size, chunk_overlap, header_split = index_settings()
    bundle = sample_index_for(model_name, chunk_size, chunk_overlap, header_split)
    chunks = bundle["chunks"]
    embeddings = embeddings_for(model_name)

    # Verify we're using the same embeddings as the fixture.
    assert model_name == fixture["embeddings_model"], (
        f"Embeddings mismatch: test uses {model_name}, "
        f"fixture was recorded with {fixture['embeddings_model']}"
    )

    # Step 2: build our custom store.
    store = build_vector_store(chunks, embeddings=embeddings)

    # Step 3: get the question from the fixture and search our store.
    question_data = fixture["questions"][question_index]
    query = question_data["query"]
    k = question_data["k"]
    expected_results = question_data["results"]

    our_results = store.similarity_search_with_score(query, k=k)

    # Step 4: assert our results match the fixture.
    assert len(our_results) == len(expected_results), (
        f"Result count mismatch for '{query}': "
        f"our={len(our_results)}, fixture={len(expected_results)}"
    )

    for idx, ((doc, score), expected) in enumerate(zip(our_results, expected_results)):
        # Compute fingerprint for our result.
        our_fingerprint = chunk_fingerprint(
            doc.page_content, doc.metadata.get("page", -1), doc.metadata.get("start_index", -1)
        )

        # Assert fingerprint matches.
        assert our_fingerprint == expected["fingerprint"], (
            f"Doc {idx} fingerprint mismatch for '{query}': "
            f"our={our_fingerprint}, fixture={expected['fingerprint']}"
        )

        # Assert score matches within tolerance.
        expected_score = expected["score"]
        assert abs(score - expected_score) < 1e-5, (
            f"Doc {idx} score mismatch for '{query}': "
            f"our={score:.6f}, fixture={expected_score:.6f}, diff={abs(score - expected_score):.8f}"
        )


def test_new_faiss_store_works_without_langchain_community():
    """Verify our FAISS store works standalone.

    Story: after removal, the new store must still build, search, and return results.
    Steps: 1 load chunks, 2 build store, 3 search, 4 assert results shape and content.
    Downstream: CI runs this after langchain-community is uninstalled.
    """
    # Step 1: load sample NDA chunks and embeddings.
    model_name, chunk_size, chunk_overlap, header_split = index_settings()
    bundle = sample_index_for(model_name, chunk_size, chunk_overlap, header_split)
    chunks = bundle["chunks"]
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
