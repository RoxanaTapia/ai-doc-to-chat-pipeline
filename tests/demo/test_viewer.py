"""The document viewer, the proof panel, and the merged page links."""

from __future__ import annotations

import session_page as page
from paths import repo_root
from session_page import DEMO_DIR, TERM_CHIP_KEY

from document.preview import count_pages
from document.viewer import full_pdf_link, outline_thumbnail
from shared.page_chrome import merged_walkthrough_html
from shared.page_copy import visitor_dash
from shared.theme import _THEME_CSS

PROJECT_ROOT = repo_root()
SAMPLE_NDA = PROJECT_ROOT / "docs" / "product" / "sample-nda.pdf"


def test_visitor_dash_matches_the_copy() -> None:
    """Section headings use the same hyphen as the rest of the copy."""
    assert visitor_dash("Section 4 – Term") == "Section 4 - Term"
    assert visitor_dash("Section 4 — Term") == "Section 4 - Term"
    assert visitor_dash("Section 4 - Term") == "Section 4 - Term"
    assert visitor_dash("non-disclosure") == "non-disclosure"


def test_sample_document_has_every_page_and_a_new_tab_link() -> None:
    pdf_bytes = SAMPLE_NDA.read_bytes()
    assert count_pages(pdf_bytes) == 3
    link = full_pdf_link(pdf_bytes)
    assert "Open the full PDF" in link
    assert 'target="_blank"' in link
    assert "data:application/pdf;base64," in link
    outlined = outline_thumbnail(_tiny_png())
    assert outlined[:8] == b"\x89PNG\r\n\x1a\n"


def _tiny_png() -> bytes:
    import io

    from PIL import Image

    image = Image.new("RGB", (24, 32), (255, 255, 255))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_theme_stacks_the_proof_and_hides_text_behind_the_header() -> None:
    assert "background: var(--app-bg) !important;" in _THEME_CSS
    assert ".dk-header" in _THEME_CSS
    assert "the proof column sits beside the answer" in _THEME_CSS
    assert "the highlighted page stacks under the answer" in _THEME_CSS
    desktop, _, mobile = _THEME_CSS.partition("the highlighted page stacks under the answer")
    assert "flex-wrap: nowrap !important" in desktop
    assert "flex: 1 1 100% !important" in mobile
    merged = merged_walkthrough_html("3 questions · 3 sources · 1 honest no", "Dummy")
    assert merged.count("Book a call") == 1
    assert merged.count("Back to portfolio") == 1
    assert "Sample walkthrough" in merged
    assert "Built by Roxana Tapia" in merged


def test_document_chip_opens_any_page_with_thumbnails(stub_env) -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception
    at.button("sample_doc_chip").click()
    at.run(timeout=30)
    assert not at.exception
    blob = page.markdown_blob(at)
    assert "Open the full PDF" in blob
    assert 'target="_blank"' in blob
    assert "Page 1" in blob
    labels = [str(getattr(btn, "label", "") or "") for btn in at.button]
    assert "Page 2" in labels
    assert "Page 3" in labels
    at.button("doc_thumb_3").click()
    at.run(timeout=30)
    assert not at.exception
    assert page.session_get(at, "doc_page") == 3
    assert "Page 3" in page.markdown_blob(at)


def test_page_badge_opens_the_highlighted_page(stub_env) -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception
    at.button(TERM_CHIP_KEY).click()
    at.run(timeout=30)
    assert not at.exception
    preview = [
        btn for btn in at.button if str(getattr(btn, "key", "") or "").startswith("preview_")
    ]
    assert preview
    preview[0].click()
    at.run(timeout=30)
    assert not at.exception
    blob = page.markdown_blob(at)
    assert "app-proof" in blob
    assert "Section 4 - Term" in blob
    assert "\u2013" not in blob
    assert "\u2014" not in blob
