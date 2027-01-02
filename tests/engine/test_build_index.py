"""One engine call turns a PDF into the same chunks and index as the three stages."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_doc.build_index import build_index
from ai_doc.chunking.sections import chunk_pages
from ai_doc.index.sample import build_faiss_index, index_settings, sample_nda_path
from ai_doc.ingest.pages import extract_pdf, page_text_counts

SAMPLE_NDA = sample_nda_path()


@pytest.fixture
def stub_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USE_STUB_EMBEDDINGS", "1")


def _settings() -> tuple[str, int, int, bool]:
    return index_settings()


def test_build_index_matches_ingest_chunk_and_index(stub_embeddings: None) -> None:
    """The sample NDA keeps the chunks and page counts of the three stages."""
    model_name, chunk_size, chunk_overlap, header_split = _settings()
    extracted = extract_pdf(SAMPLE_NDA, enable_ocr=False)
    expected_chunks = chunk_pages(
        extracted.page_docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        split_on_legal_headers=header_split,
    )
    expected_store = build_faiss_index(expected_chunks, model_name)
    text_pages, blank_pages = page_text_counts(extracted.page_docs)

    indexed = build_index(
        SAMPLE_NDA,
        enable_ocr=False,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        split_on_legal_headers=header_split,
        embedding_model=model_name,
    )

    assert [chunk.page_content for chunk in indexed.chunks] == [
        chunk.page_content for chunk in expected_chunks
    ]
    assert [chunk.metadata for chunk in indexed.chunks] == [
        chunk.metadata for chunk in expected_chunks
    ]
    assert indexed.char_count == len(extracted.preview_text.strip())
    assert indexed.text_pages == text_pages
    assert indexed.blank_pages == blank_pages
    assert indexed.vector_store is not None
    assert indexed.vector_store.index.ntotal == expected_store.index.ntotal
    assert len(indexed.page_docs) == len(extracted.page_docs)


def test_build_index_reports_each_step(stub_embeddings: None) -> None:
    """The optional step hook sees ingest, chunk, embed, then index."""
    model_name, chunk_size, chunk_overlap, header_split = _settings()
    seen: list[str] = []

    build_index(
        SAMPLE_NDA,
        enable_ocr=False,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        split_on_legal_headers=header_split,
        embedding_model=model_name,
        on_step=seen.append,
    )

    assert seen == ["ingest", "chunk", "embed", "index"]


def test_build_index_skips_faiss_when_the_pdf_has_no_text(
    stub_embeddings: None, tmp_path: Path
) -> None:
    """A PDF with empty pages returns no chunks and no index."""
    path = tmp_path / "blank.pdf"
    _write_text_pdf(path, [" ", " "])
    model_name, chunk_size, chunk_overlap, header_split = _settings()
    seen: list[str] = []

    indexed = build_index(
        path,
        enable_ocr=False,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        split_on_legal_headers=header_split,
        embedding_model=model_name,
        on_step=seen.append,
    )

    assert indexed.chunks == []
    assert indexed.vector_store is None
    assert indexed.blank_pages == 2
    assert indexed.text_pages == 0
    assert seen == ["ingest", "chunk", "embed"]


def test_build_index_rejects_a_file_that_is_not_a_pdf(tmp_path: Path) -> None:
    """A renamed text file still raises, so the demo can show the error line."""
    path = tmp_path / "notes.pdf"
    path.write_text("this is a plain text file renamed to look like a pdf\n")
    model_name, chunk_size, chunk_overlap, header_split = _settings()
    with pytest.raises(RuntimeError):
        build_index(
            path,
            enable_ocr=False,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            split_on_legal_headers=header_split,
            embedding_model=model_name,
        )


def _write_text_pdf(path: Path, pages: list[str]) -> None:
    """Write a small text PDF with one Helvetica line block per page."""
    objects: list[bytes] = []

    def add(payload: str) -> int:
        objects.append(payload.encode("latin-1"))
        return len(objects)

    add("<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{3 + i * 2} 0 R" for i in range(len(pages)))
    add(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    font_id = 3 + len(pages) * 2
    for index, text in enumerate(pages):
        page_id = 3 + index * 2
        content_id = page_id + 1
        drawn = ["BT", "/F1 11 Tf", "50 760 Td", f"({text}) Tj", "ET"]
        stream = "\n".join(drawn).encode("latin-1")
        add(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>"
        )
        add(f"<< /Length {len(stream)} >>\nstream\n{stream.decode('latin-1')}\nendstream")
    add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    offsets = [0]
    body = bytearray(b"%PDF-1.4\n")
    for number, payload in enumerate(objects, start=1):
        offsets.append(len(body))
        body.extend(f"{number} 0 obj\n".encode("ascii"))
        body.extend(payload)
        body.extend(b"\nendobj\n")
    xref_at = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    body.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        body.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    body.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n"
        ).encode("ascii")
    )
    path.write_bytes(bytes(body))
