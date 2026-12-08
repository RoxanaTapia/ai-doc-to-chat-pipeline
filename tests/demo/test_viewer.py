"""The page sheet, the quoted passage, and the merged page links."""

from __future__ import annotations

import session_page as page
from paths import repo_root
from session_page import DEMO_DIR, TERM_CHIP_KEY

from answer.cite.proof_panel import full_pdf_link
from answer.cite.sources_panel import highlighted_quote_html
from shared.page_chrome import merged_walkthrough_html
from shared.page_copy import visitor_dash
from shared.theme import _THEME_CSS

PROJECT_ROOT = repo_root()
SAMPLE_NDA = PROJECT_ROOT / "docs" / "product" / "sample-nda.pdf"
TERM = (
    "This Agreement shall remain in effect for a period of three (3) years "
    "from the date of signing."
)


def test_visitor_dash_matches_the_copy() -> None:
    """Section headings use the same hyphen as the rest of the copy."""
    assert visitor_dash("Section 4 – Term") == "Section 4 - Term"
    assert visitor_dash("Section 4 — Term") == "Section 4 - Term"
    assert visitor_dash("Section 4 - Term") == "Section 4 - Term"
    assert visitor_dash("non-disclosure") == "non-disclosure"


def test_quote_marks_the_cited_sentence() -> None:
    quote = f"Section 4 - Term {TERM}"
    html = highlighted_quote_html(quote, f"Three years. {TERM}")
    assert "app-quote-hit" in html
    assert TERM in html
    assert "Section 4 - Term" in html
    assert "<mark" in html
    assert html.index("Section 4 - Term") < html.index("<mark")


def test_full_pdf_link_opens_a_new_tab() -> None:
    link = full_pdf_link(SAMPLE_NDA.read_bytes())
    assert "Open the full PDF" in link
    assert 'target="_blank"' in link
    assert 'rel="noopener noreferrer"' in link
    assert "data:application/pdf;base64," in link
    assert "doc_thumb_" not in link


def test_theme_uses_a_sheet_and_an_opaque_header() -> None:
    assert "background: var(--app-bg) !important;" in _THEME_CSS
    assert ".dk-header" in _THEME_CSS
    assert "a side sheet" in _THEME_CSS
    assert "a bottom sheet" in _THEME_CSS
    assert "st-key-page_sheet" in _THEME_CSS
    assert "the proof column sits beside the answer" not in _THEME_CSS
    assert "st-key-doc_thumb_" not in _THEME_CSS
    assert "app-quote-hit" in _THEME_CSS
    desktop, _, mobile = _THEME_CSS.partition("a bottom sheet")
    assert "right: 0.8rem;" in desktop
    assert "height: 72vh;" in mobile
    merged = merged_walkthrough_html("3 questions · 3 sources · 1 honest no")
    assert "Dummy" not in merged
    assert "app-how__line" not in merged
    assert merged.count("Book a call") == 1
    assert merged.count("Back to portfolio") == 1
    assert "Sample walkthrough" in merged
    assert "Built by Roxana Tapia" in merged
    js = (DEMO_DIR / "shared" / "theme" / "ask_pending.js").read_text(encoding="utf-8")
    assert "closeSheetOnEsc" in js
    assert "openPdfInNewTab" in js
    assert "window.scrollBy" not in js


def test_page_badge_opens_the_sheet_and_keeps_the_quote(stub_env) -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception
    at.button(TERM_CHIP_KEY).click()
    at.run(timeout=30)
    assert not at.exception
    blob = page.markdown_blob(at)
    assert "app-inline-quote" in blob
    assert "app-quote-hit" in blob
    assert "Section 4 - Term" in blob
    assert "app-sheet" not in blob
    labels = [str(getattr(btn, "label", "") or "") for btn in at.button]
    assert "Page 1" not in labels
    preview = [
        btn for btn in at.button if str(getattr(btn, "key", "") or "").startswith("preview_")
    ]
    assert preview
    preview[0].click()
    at.run(timeout=30)
    assert not at.exception
    blob = page.markdown_blob(at)
    assert "app-sheet" in blob
    assert "Open the full PDF" in blob
    assert 'target="_blank"' in blob
    assert "app-inline-quote" in blob
    assert "doc_thumb_" not in " ".join(str(getattr(btn, "key", "") or "") for btn in at.button)
    assert at.button("sheet_close") is not None


def test_document_chip_opens_the_sheet_without_thumbnails(stub_env) -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception
    at.button("sample_doc_chip").click()
    at.run(timeout=30)
    assert not at.exception
    blob = page.markdown_blob(at)
    assert "app-sheet" in blob
    assert "Open the full PDF" in blob
    assert 'target="_blank"' in blob
    assert "Pages" not in blob
    keys = {str(getattr(btn, "key", "") or "") for btn in at.button}
    assert "doc_thumb_1" not in keys
    assert "doc_thumb_2" not in keys
    assert "sheet_close" in keys
