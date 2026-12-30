"""Unreadable PDF uploads: friendly copy, drop bad file, Ask stays off."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_doc.rag.ingest.pages import extract_pdf
from tour.copy.sentences import CLIENT_COPY

FRIENDLY = "We couldn't read this PDF. Try another file."


def test_pdf_unreadable_copy_is_plain() -> None:
    assert CLIENT_COPY["pdf_unreadable"] == FRIENDLY
    assert "/tmp" not in FRIENDLY
    assert "Failed to open" not in FRIENDLY


def test_extract_pdf_rejects_corrupt_bytes(tmp_path: Path) -> None:
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4\nnot a real pdf body")
    with pytest.raises(RuntimeError) as exc_info:
        extract_pdf(path, enable_ocr=False)
    detail = str(exc_info.value)
    assert "Failed to open" in detail or "pdf" in detail.lower()
    assert str(path) in detail


def test_extract_pdf_rejects_renamed_txt(tmp_path: Path) -> None:
    path = tmp_path / "notes.pdf"
    path.write_text("this is a plain text file renamed to look like a pdf\n")
    with pytest.raises(RuntimeError) as exc_info:
        extract_pdf(path, enable_ocr=False)
    detail = str(exc_info.value)
    assert str(path) in detail


def test_mark_upload_unreadable_drops_file_and_index() -> None:
    """After a bad upload, cache and index are gone so Ask cannot answer from the sample."""
    from document import take_upload
    from document.take_upload import mark_upload_unreadable

    class _State(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError as exc:
                raise AttributeError(name) from exc

        def __setattr__(self, name, value):
            self[name] = value

        def pop(self, key, default=None):
            return dict.pop(self, key, default)

    fake = _State(
        vector_store=object(),
        chunks=["leftover sample"],
        current_file="sample-nda.pdf",
        last_processed_name="sample-nda.pdf",
        last_processed_hash="abc",
        uploaded_pdf_bytes=b"%PDF-1.4\nbad",
        uploaded_pdf_name="corrupt.pdf",
        uploaded_pdf_hash="deadbeef",
        bm25_state=None,
        indexed_doc_stats={"file_name": "sample-nda.pdf", "pages": 3},
        last_generation_error=None,
        sample_preload_failed=False,
        uploader_key_version=2,
        own_pdf_mode=True,
        show_own_pdf=True,
        _uploader_widget_had_file=True,
        messages=[{"role": "user", "content": "hi"}],
        last_retrieval_mode=None,
        doc_status="ready",
        doc_status_detail="Sample NDA · 3 pages",
    )
    previous = take_upload.st.session_state
    take_upload.st.session_state = fake
    try:
        mark_upload_unreadable()
        assert fake.vector_store is None
        assert fake.chunks is None
        assert "uploaded_pdf_bytes" not in fake
        assert "uploaded_pdf_name" not in fake
        assert "uploaded_pdf_hash" not in fake
        assert fake.uploader_key_version == 3
        assert fake._uploader_widget_had_file is False
        assert fake.doc_status == "error"
        assert fake.doc_status_detail == FRIENDLY
        assert "/tmp" not in fake.doc_status_detail
        assert "Failed to open" not in fake.doc_status_detail
        assert fake.sample_preload_failed is True
        assert fake.own_pdf_mode is True
        assert fake.show_own_pdf is True
        assert fake.messages == []
    finally:
        take_upload.st.session_state = previous


def test_refusal_timing_is_skipped() -> None:
    """A refusal with no clock must not invent an Answered-in line."""
    from ai_doc.rag.answer.checks import INSUFFICIENT_CONTEXT_ANSWER
    from tour.chat.bubble import answer_bubble

    html = answer_bubble(
        "What is the penalty fee?",
        {
            "content": INSUFFICIENT_CONTEXT_ANSWER,
            "sources": [],
            "refusal": True,
        },
    )
    assert "This document doesn" in html
    assert "cover that" in html
    assert "Answered in" not in html
    assert "&#x27;" in html
    timed = answer_bubble(
        "How long?",
        {
            "content": "3 years",
            "sources": [],
            "timing": {"total_ms": 1200.0, "retrieval_ms": 200.0, "generation_ms": 1000.0},
        },
    )
    assert "Answered in" in timed
    assert "<script>" not in timed


def test_answer_body_html_is_escaped() -> None:
    """Model/PDF HTML in the body must not be rendered as markup."""
    from tour.chat.bubble import answer_bubble

    html = answer_bubble(
        "which law?",
        {
            "content": "<script>alert(1)</script>\n\n<span>Spain</span>",
            "sources": [],
            "timing": {"total_ms": 500.0},
        },
    )
    assert "<script>" not in html
    assert "&lt;script&gt;" in html or "&lt;span&gt;" in html
    assert "Answered in" in html
