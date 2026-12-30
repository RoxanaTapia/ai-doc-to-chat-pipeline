"""pypdfium2 is the only runtime PDF library, and one lock guards it.

Story: PDFium is not thread-safe, and Streamlit runs sessions in threads.
Steps: check the lock, then check that runtime code does not import PyMuPDF.
Downstream: ingest and the page preview share the locked PDFium helpers.
"""

from __future__ import annotations

import threading

from paths import repo_root

from ai_doc.ingest.page_chars import read_page_chars
from ai_doc.ingest.page_text import read_page_texts
from ai_doc.ingest.pdfium_lock import run_pdfium

PROJECT_ROOT = repo_root()

SAMPLE_NDA = PROJECT_ROOT / "docs" / "product" / "sample-nda.pdf"


def test_run_pdfium_runs_one_job_at_a_time() -> None:
    """Two threads cannot be inside PDFium together.

    Story: Streamlit sessions share one process.
    Steps: start two jobs that sleep under the lock, then read the order.
    Downstream: text extraction and rendering stay on this lock.
    """
    order: list[str] = []
    first_inside = threading.Event()
    release = threading.Event()

    def job(name: str) -> None:
        order.append(name + " start")
        if not first_inside.is_set():
            first_inside.set()
            assert release.wait(2)
        order.append(name + " end")

    first = threading.Thread(target=lambda: run_pdfium(lambda: job("a")))
    second = threading.Thread(target=lambda: run_pdfium(lambda: job("b")))
    first.start()
    second.start()
    assert first_inside.wait(2)
    release.set()
    first.join()
    second.join()
    assert order in (
        ["a start", "a end", "b start", "b end"],
        ["b start", "b end", "a start", "a end"],
    )


def test_page_text_and_character_text_match() -> None:
    """The preview searches the same text ingest stores."""
    texts = read_page_texts(SAMPLE_NDA)
    assert len(texts) == 3
    for index, text in enumerate(texts):
        layout = read_page_chars(SAMPLE_NDA.read_bytes(), index)
        assert layout is not None
        assert layout.text == text


def test_only_the_helper_imports_pypdfium2() -> None:
    """Runtime code reaches PDFium through the locked helper."""
    found: list[str] = []
    for root in (PROJECT_ROOT / "src", PROJECT_ROOT / "apps"):
        for path in root.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            if "import pypdfium2" in text or "from pypdfium2" in text:
                found.append(path.relative_to(PROJECT_ROOT).as_posix())
    assert sorted(found) == [
        "src/ai_doc/ingest/open_pdf.py",
        "src/ai_doc/ingest/page_chars.py",
        "src/ai_doc/ingest/page_text.py",
    ]


def test_runtime_does_not_import_pymupdf() -> None:
    """The app image does not import PyMuPDF."""
    for root in (PROJECT_ROOT / "src", PROJECT_ROOT / "apps"):
        for path in root.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            assert "pymupdf" not in text
            assert "import fitz" not in text
