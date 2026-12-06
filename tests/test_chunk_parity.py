"""The sample NDA still chunks the same way after the Chunk swap.

Story: step 2 of #294 replaces LangChain Document with our Chunk. The texts,
pages, and metadata of the sample NDA must stay the ones recorded from main.
Steps: load the fixture, chunk the sample NDA with the same settings, compare
each chunk's text and metadata.
Downstream: a drift in splitting or section tags fails this test.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import cast

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ai_doc.rag.chunk import chunk_pages  # noqa: E402
from ai_doc.rag.chunk_type import Chunk  # noqa: E402
from ai_doc.rag.index import index_settings, sample_nda_path  # noqa: E402
from ai_doc.rag.ingest import extract_pdf  # noqa: E402

FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "sample_nda_chunks.json"


@dataclass(frozen=True)
class RecordedChunk:
    """One chunk from the fixture: text plus metadata."""

    page_content: str
    metadata: dict[str, object]


@dataclass(frozen=True)
class ChunkFixture:
    """Settings and chunks recorded from main."""

    source: str
    chunk_size: int
    chunk_overlap: int
    split_on_legal_headers: bool
    chunks: list[RecordedChunk]


def _require_str(value: object, label: str) -> str:
    if isinstance(value, str):
        return value
    raise TypeError(label)


def _require_int(value: object, label: str) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise TypeError(label)


def _require_bool(value: object, label: str) -> bool:
    if isinstance(value, bool):
        return value
    raise TypeError(label)


def _object_dict(value: object) -> dict[str, object]:
    """Copy a JSON object into a dict[str, object]."""
    if not isinstance(value, dict):
        raise TypeError("object")
    copied: dict[str, object] = {}
    for key, item in cast(dict[object, object], value).items():
        if not isinstance(key, str):
            raise TypeError("key")
        copied[key] = item
    return copied


def _object_list(value: object) -> list[object]:
    """Copy a JSON array into a list[object]."""
    if not isinstance(value, list):
        raise TypeError("list")
    return list(cast(list[object], value))


def _json_object(path: Path) -> dict[str, object]:
    """Read a JSON object. json.loads is Any, so this is the only cast."""
    loaded: object = json.loads(path.read_text())  # pyright: ignore[reportAny]
    return _object_dict(loaded)


def load_chunk_fixture() -> ChunkFixture:
    """Load the chunk texts and metadata recorded from main."""
    parsed = _json_object(FIXTURE_PATH)
    chunks: list[RecordedChunk] = []
    for entry in _object_list(parsed["chunks"]):
        fields = _object_dict(entry)
        chunks.append(
            RecordedChunk(
                page_content=_require_str(fields["page_content"], "page_content"),
                metadata=_object_dict(fields["metadata"]),
            )
        )
    return ChunkFixture(
        source=_require_str(parsed["source"], "source"),
        chunk_size=_require_int(parsed["chunk_size"], "chunk_size"),
        chunk_overlap=_require_int(parsed["chunk_overlap"], "chunk_overlap"),
        split_on_legal_headers=_require_bool(
            parsed["split_on_legal_headers"],
            "split_on_legal_headers",
        ),
        chunks=chunks,
    )


def test_sample_nda_chunk_fixture_exists() -> None:
    """The recorded fixture names the sample NDA and at least one chunk."""
    fixture = load_chunk_fixture()
    assert fixture.source == "sample-nda.pdf"
    assert len(fixture.chunks) > 0


def test_sample_nda_chunks_match_recorded_fixture() -> None:
    """Chunk texts, pages, and metadata match the recording from main.

    Story: rebuild the sample NDA chunks and compare them to the fixture.
    Steps: 1 load the fixture and current settings, 2 chunk the PDF, 3 compare.
    Downstream: FAISS parity stays meaningful only if these chunks do not move.
    """
    # Step 1: the recording and the settings it was built with.
    fixture = load_chunk_fixture()
    _model_name, chunk_size, chunk_overlap, header_split = index_settings()
    assert chunk_size == fixture.chunk_size
    assert chunk_overlap == fixture.chunk_overlap
    assert header_split == fixture.split_on_legal_headers

    # Step 2: chunk the same PDF the fixture used.
    extracted = extract_pdf(sample_nda_path(), enable_ocr=False)
    chunks = chunk_pages(
        extracted.page_docs,
        chunk_size=fixture.chunk_size,
        chunk_overlap=fixture.chunk_overlap,
        split_on_legal_headers=fixture.split_on_legal_headers,
    )

    # Step 3: same count, same text, same metadata, and our own type.
    assert len(chunks) == len(fixture.chunks)
    for index, (chunk, expected) in enumerate(zip(chunks, fixture.chunks, strict=True)):
        assert isinstance(chunk, Chunk)
        assert chunk.page_content == expected.page_content, f"chunk {index} text changed"
        assert dict(chunk.metadata) == expected.metadata, f"chunk {index} metadata changed"


def test_chunk_metadata_write_stays_on_the_same_object() -> None:
    """A frozen Chunk still accepts in-place metadata writes.

    Story: section tags and similarity scores are written on the metadata dict.
    Steps: build one chunk, write a key, read it back from the same object.
    Downstream: annotate_chunk_sections and ranking rely on that write.
    """
    chunk = Chunk(page_content="3. Obligations", metadata={"page": 2})
    chunk.metadata["section"] = "3"
    assert chunk.metadata["section"] == "3"
