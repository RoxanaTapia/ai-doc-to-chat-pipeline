"""The one-line answer headline."""

from __future__ import annotations

from demo_text import demo_text
from paths import repo_root

from ai_doc.rag.chunking.chunk import Chunk
from ai_doc.rag.ingest.pages import page_text_counts
from answer.cite.answer_text import (
    display_answer_parts,
    strip_headline_markup,
)
from answer.cite.timing import format_elapsed_ms, response_timing_caption
from document.preview import (
    page_index,
)

PROJECT_ROOT = repo_root()
DEMO_DIR = PROJECT_ROOT / "apps" / "demo"

SECTION_4_SENTENCE = (
    "This Agreement shall remain in effect for a period of three (3) years "
    "from the date of signing."
)
GOVERNING_LAW_QUOTE = (
    "This Agreement shall be governed by the laws of Spain. "
    "Any dispute arising hereunder shall be resolved exclusively in the courts of Madrid."
)

SAMPLE_NDA = PROJECT_ROOT / "docs" / "product" / "sample-nda.pdf"


def test_timing_caption_formats_sub_second() -> None:
    """Sub-second look-ups keep two decimals; refusals hide timing in the card."""
    assert format_elapsed_ms(32) == "0.03s"
    assert format_elapsed_ms(90) == "0.09s"
    assert format_elapsed_ms(100) == "0.1s"
    assert format_elapsed_ms(1500) == "1.5s"
    assert response_timing_caption(total_ms=32.0) == "Answered in 0.03s"
    assert "0.0s" not in response_timing_caption(total_ms=32.0)
    assert "0.0s" not in response_timing_caption(total_ms=90.0)


def test_answer_text_is_all_body() -> None:
    """A short fact and a long sentence both stay in the body. No headline."""
    headline, body = display_answer_parts("3 years\n\nThe term runs from the signing date.")
    assert headline == ""
    assert body.startswith("3 years")
    assert "signing date" in body
    assert "..." not in body

    heading, rest = display_answer_parts("Spain / Madrid\n\nGoverning law is Spain.")
    assert heading == ""
    assert "Spain / Madrid" in rest
    assert "Governing law" in rest


def test_page_text_counts_ignore_blank_pages() -> None:
    docs = [
        Chunk(page_content="Section 4 - Term", metadata={"page": 1}),
        Chunk(page_content="   ", metadata={"page": 2}),
        Chunk(page_content="Spain / Madrid", metadata={"page": 3}),
    ]
    text_pages, blank_pages = page_text_counts(docs)
    assert text_pages == 2
    assert blank_pages == 1


def test_headline_strips_markdown_emphasis() -> None:
    assert strip_headline_markup("**3 years**") == "3 years"
    headline, body = display_answer_parts("**3 years**\n\nThe term runs from signing.")
    assert headline == ""
    assert body.startswith("3 years")
    assert "signing" in body
    fallback, plain = display_answer_parts("**12 months**", "three (3) years from the date")
    assert fallback == ""
    assert "12 months" in plain


def test_page_index_is_one_based() -> None:
    assert page_index(2) == 1
    assert page_index("3") == 2
    assert page_index(0) is None
    assert page_index("x") is None


def test_working_timer_stays_in_developer_mode() -> None:
    text = demo_text("answer/busy_screen.py")
    assert "Working…" in text
    assert "script_ctx is not None and st.session_state[DEVELOPER_MODE]" in text


def test_sample_nda_copy_matches_pdf() -> None:
    from ai_doc.rag.ingest.pdfium import read_page_texts

    pages = read_page_texts(SAMPLE_NDA)
    assert len(pages) == 3
    assert "Section 4 - Term" in pages[1]
    assert SECTION_4_SENTENCE in " ".join(pages[1].split())
    assert "Section 7 - Governing Law" in pages[2]
    assert GOVERNING_LAW_QUOTE in " ".join(pages[2].split())
