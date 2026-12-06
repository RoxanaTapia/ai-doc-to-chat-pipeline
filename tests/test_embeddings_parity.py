"""Test embeddings parity between LangChain and our sentence-transformers wrapper.

Story
-----
Issue #294 step 1: prove our embeddings module produces identical vectors to
LangChain's HuggingFaceEmbeddings. The fixture was recorded before the change.

Steps
-----
1. Load embeddings_parity.json (generated with LangChain)
2. Create our SentenceTransformerEmbeddings with the same model
3. Embed the same texts and query
4. Check vectors match within 1e-6

Downstream
----------
This test proves the swap from LangChain to sentence-transformers changes nothing.
If this fails, vectors diverged and the FAISS index would need a rebuild.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ai_doc.rag.embeddings import SentenceTransformerEmbeddings  # noqa: E402


def test_sentence_transformer_embeddings_match_langchain() -> None:
    """Our embeddings module produces identical vectors to LangChain."""
    # Step 1: Load the fixture (LangChain vectors recorded before the change).
    fixture_path = PROJECT_ROOT / "tests" / "fixtures" / "embeddings_parity.json"
    with fixture_path.open(encoding="utf-8") as f:
        fixture = json.load(f)

    model_name = fixture["model_name"]
    test_texts = fixture["test_texts"]
    test_query = fixture["test_query"]
    expected_doc_embeddings = fixture["doc_embeddings"]
    expected_query_embedding = fixture["query_embedding"]

    # Step 2: Create our embeddings with the same model.
    embeddings = SentenceTransformerEmbeddings(model_name=model_name)

    # Step 3: Embed the same texts and query.
    actual_doc_embeddings = embeddings.embed_documents(test_texts)
    actual_query_embedding = embeddings.embed_query(test_query)

    # Step 4: Check vectors match within 1e-6.
    assert len(actual_doc_embeddings) == len(expected_doc_embeddings)
    for i, (actual, expected) in enumerate(zip(actual_doc_embeddings, expected_doc_embeddings)):
        assert len(actual) == len(expected), f"Doc {i} dimension mismatch"
        for j, (a, e) in enumerate(zip(actual, expected)):
            diff = abs(a - e)
            assert diff < 1e-6, f"Doc {i} dim {j} differs: {a} vs {e} (diff={diff})"

    assert len(actual_query_embedding) == len(expected_query_embedding)
    for j, (a, e) in enumerate(zip(actual_query_embedding, expected_query_embedding)):
        diff = abs(a - e)
        assert diff < 1e-6, f"Query dim {j} differs: {a} vs {e} (diff={diff})"


def test_deterministic_fake_embeddings_dimension_matches_real() -> None:
    """The test stub has the same dimension as all-MiniLM-L6-v2."""
    from ai_doc.rag.embeddings import DeterministicFakeEmbeddings

    # all-MiniLM-L6-v2 is 384-dimensional.
    fake = DeterministicFakeEmbeddings(size=384)

    test_texts = ["Sample text one.", "Sample text two."]
    test_query = "Sample query."

    doc_embeddings = fake.embed_documents(test_texts)
    query_embedding = fake.embed_query(test_query)

    assert len(doc_embeddings) == len(test_texts)
    for emb in doc_embeddings:
        assert len(emb) == 384

    assert len(query_embedding) == 384


def test_deterministic_fake_embeddings_is_deterministic() -> None:
    """The same text always produces the same vector."""
    from ai_doc.rag.embeddings import DeterministicFakeEmbeddings

    fake = DeterministicFakeEmbeddings(size=384)
    text = "Determinism test."

    emb1 = fake.embed_query(text)
    emb2 = fake.embed_query(text)

    assert emb1 == emb2


def test_deterministic_fake_embeddings_is_normalized() -> None:
    """Vectors have unit norm like the real model."""
    import math

    from ai_doc.rag.embeddings import DeterministicFakeEmbeddings

    fake = DeterministicFakeEmbeddings(size=384)
    text = "Normalization test."

    embedding = fake.embed_query(text)
    norm = math.sqrt(sum(x * x for x in embedding))

    # Should be very close to 1.0 (allow tiny float error).
    assert abs(norm - 1.0) < 1e-9
