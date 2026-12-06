"""Generate embeddings parity fixture for issue #294 step 1.

Story
-----
Before switching from LangChain to our own embeddings module, record the exact
vectors LangChain produces for a few fixed sentences. The test then checks our
module matches within 1e-6.

Steps
-----
1. Import langchain_huggingface.HuggingFaceEmbeddings
2. Create the model with all-MiniLM-L6-v2
3. Embed a few test sentences and one query
4. Write to embeddings_parity.json

Downstream
----------
Run once before the change. The test reads embeddings_parity.json and compares
our new module's output.

Usage
-----
    python tests/fixtures/make_embeddings_parity_fixture.py
"""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    """Generate embeddings_parity.json from LangChain HuggingFaceEmbeddings."""
    # Step 1: Import langchain_huggingface (must run before the change).
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError as exc:
        raise RuntimeError(
            "langchain_huggingface not installed. "
            "This script must run before the change to our own embeddings."
        ) from exc

    # Step 2: Create the model with the same settings as production.
    model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Step 3: Embed a few test sentences and one query.
    test_texts = [
        "This is a test document.",
        "Another example sentence for embeddings.",
        "Confidential Information means trade secrets and proprietary data.",
        "The Receiving Party shall hold all information in strict confidence.",
    ]
    test_query = "What does confidential information mean?"

    doc_embeddings = model.embed_documents(test_texts)
    query_embedding = model.embed_query(test_query)

    # Step 4: Write to embeddings_parity.json.
    fixture = {
        "model_name": "all-MiniLM-L6-v2",
        "test_texts": test_texts,
        "test_query": test_query,
        "doc_embeddings": doc_embeddings,
        "query_embedding": query_embedding,
        "dimension": len(query_embedding),
    }

    output_path = Path(__file__).parent / "embeddings_parity.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(fixture, f, indent=2)

    print(f"✓ Wrote {output_path}")
    print(f"  Model: {fixture['model_name']}")
    print(f"  Dimension: {fixture['dimension']}")
    print(f"  Test texts: {len(test_texts)}")
    print(f"  Doc embeddings: {len(doc_embeddings)}")
    print(f"  Query embedding: {len(query_embedding)}")


if __name__ == "__main__":
    main()
