"""Record sample NDA chunk texts, pages, and metadata.

Story: step 2 of #294 swaps LangChain Document for our Chunk. This script
writes the chunks that main produced, so the parity test can prove the swap
did not change the text, the page, or the metadata.
Steps: read the sample NDA, chunk it with the config settings, write JSON.
Downstream: tests/engine/test_chunks.py loads the fixture and rebuilds the chunks.

Record it from main, before the Chunk swap:

    git worktree add /tmp/main-chunk-baseline <main-sha>
    PYTHONPATH=/tmp/main-chunk-baseline/src python tests/fixtures/make_chunk_parity_fixture.py
"""

from __future__ import annotations

import json
from pathlib import Path

from ai_doc.rag.chunking.sections import chunk_pages
from ai_doc.rag.index.sample import index_settings, sample_nda_path
from ai_doc.rag.ingest.pages import extract_pdf

PROJECT_ROOT = next(
    parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file()
)


def main() -> None:
    """Chunk the sample NDA and write texts, pages, and metadata."""
    _model_name, chunk_size, chunk_overlap, header_split = index_settings()
    path = sample_nda_path()
    extracted = extract_pdf(path, enable_ocr=False)
    chunks = chunk_pages(
        extracted.page_docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        split_on_legal_headers=header_split,
    )
    recorded: list[dict[str, object]] = []
    for chunk in chunks:
        recorded.append(
            {
                "page_content": chunk.page_content,
                "metadata": dict(chunk.metadata),
            }
        )
    fixture: dict[str, object] = {
        "source": path.name,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "split_on_legal_headers": header_split,
        "chunk_count": len(recorded),
        "chunks": recorded,
    }
    output_path = PROJECT_ROOT / "tests" / "fixtures" / "sample_nda_chunks.json"
    byte_count = output_path.write_text(json.dumps(fixture, indent=2) + "\n")
    print(f"Wrote {len(recorded)} chunks ({byte_count} bytes) to {output_path}")


if __name__ == "__main__":
    main()
