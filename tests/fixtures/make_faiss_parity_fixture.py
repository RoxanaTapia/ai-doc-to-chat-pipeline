"""Generate FAISS parity fixture from langchain-community.

Story: record what langchain-community FAISS.from_documents returns so CI tests
can verify our custom store matches without installing the sunset package.
Steps: install langchain-community==0.4.1 in a throwaway venv, run this once,
commit the JSON fixture it writes.
Downstream: tests/test_faiss_parity.py loads the fixture and asserts our store
returns the same chunks in the same order with the same scores.

Usage:
    python -m venv /tmp/fixture-venv
    source /tmp/fixture-venv/bin/activate
    pip install langchain-community==0.4.1 langchain-huggingface sentence-transformers
    cd /agent/repos/ai-doc-to-chat-pipeline
    PYTHONPATH=src python tests/fixtures/make_faiss_parity_fixture.py
    deactivate
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

# Add src to path so we can import the rag modules.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from langchain_community.vectorstores import FAISS  # noqa: E402

from ai_doc.rag.index import embeddings_for, index_settings, sample_index_for  # noqa: E402

# Questions to test with. These cover various aspects of the sample NDA.
TEST_QUESTIONS = [
    "What is Confidential Information?",
    "What are the obligations of the Receiving Party?",
    "What law governs this agreement?",
    "How long does this agreement last?",
    "What happens if confidentiality is breached?",
    "Define the term Disclosing Party",
]


def chunk_fingerprint(chunk_text: str, page: int, start_index: int) -> str:
    """Stable fingerprint for a chunk: hash of text plus metadata.

    Story: chunk object identity may not survive serialization, so we hash.
    Steps: sha256 of text prefix plus page and start_index.
    Downstream: the CI test matches our results to the fixture by fingerprint.
    """
    prefix = chunk_text[:300].encode("utf-8", errors="ignore")
    stable = hashlib.sha256(prefix + f":{page}:{start_index}".encode()).hexdigest()[:16]
    return stable


def main() -> None:
    """Build LangChain FAISS store and record search results as a fixture."""
    print("Loading sample NDA chunks...")
    model_name, chunk_size, chunk_overlap, header_split = index_settings()
    bundle = sample_index_for(model_name, chunk_size, chunk_overlap, header_split)
    chunks = bundle["chunks"]
    embeddings = embeddings_for(model_name)

    print(f"Building LangChain FAISS store with {len(chunks)} chunks...")
    print(f"  Embeddings: {model_name}")
    print("  langchain-community version: 0.4.1 (or 0.4.2)")

    # Build the old LangChain FAISS store.
    old_store = FAISS.from_documents(chunks, embeddings)

    # Record results for each test question.
    fixture = {
        "langchain_community_version": "0.4.1",
        "embeddings_model": model_name,
        "chunk_count": len(chunks),
        "questions": [],
    }

    for query in TEST_QUESTIONS:
        print(f"\nSearching: {query}")
        k = 5
        results = old_store.similarity_search_with_score(query, k=k)

        # Record each result as a fingerprint, score, and metadata.
        recorded_results = []
        for doc, score in results:
            fingerprint = chunk_fingerprint(
                doc.page_content,
                doc.metadata.get("page", -1),
                doc.metadata.get("start_index", -1),
            )
            recorded_results.append(
                {
                    "fingerprint": fingerprint,
                    "score": float(score),
                    "page": doc.metadata.get("page"),
                    "start_index": doc.metadata.get("start_index"),
                    "text_prefix": doc.page_content[:80],
                }
            )
            print(f"  {fingerprint}: page={doc.metadata.get('page')}, score={score:.6f}")

        fixture["questions"].append({"query": query, "k": k, "results": recorded_results})

    # Write the fixture to JSON.
    output_path = PROJECT_ROOT / "tests" / "fixtures" / "faiss_parity.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(fixture, f, indent=2)

    print(f"\n✅ Fixture written to {output_path}")
    print(f"   {len(fixture['questions'])} questions, {len(chunks)} chunks")


if __name__ == "__main__":
    main()
