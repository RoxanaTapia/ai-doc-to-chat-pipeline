"""pypdfium2 is the only runtime PDF library, and one lock guards it.

Story: PDFium is not thread-safe, and Streamlit runs sessions in threads.
Steps: check the lock, then check that runtime code does not import PyMuPDF.
Downstream: ingest and the page preview share src/ai_doc/rag/pdfium.py.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ai_doc.rag.pdfium import read_page_chars, read_page_texts, run_pdfium  # noqa: E402

SAMPLE_NDA = PROJECT_ROOT / "docs" / "product" / "sample-nda.pdf"


def test_run_pdfium_runs_one_job_at_a_time() -> None:
    """Two threads cannot be inside PDFium together.

    Story: Streamlit sessions share one process.
    Steps: start two jobs that sleep under the lock, then read the order.
    Downstream: text extraction and rendering stay on this lock.
    """
    order: list[str] = []

    def job(name: str) -> None:
        order.append(name + " start")
        time.sleep(0.05)
        order.append(name + " end")

    first = threading.Thread(target=lambda: run_pdfium(lambda: job("a")))
    second = threading.Thread(target=lambda: run_pdfium(lambda: job("b")))
    first.start()
    second.start()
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
    assert found == ["src/ai_doc/rag/pdfium.py"]


def test_runtime_does_not_import_pymupdf() -> None:
    """The app image does not import PyMuPDF."""
    for root in (PROJECT_ROOT / "src", PROJECT_ROOT / "apps"):
        for path in root.rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            assert "pymupdf" not in text
            assert "import fitz" not in text
