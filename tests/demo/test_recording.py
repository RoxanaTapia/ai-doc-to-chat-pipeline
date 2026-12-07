"""Polish for the sample recording: chip, highlight, headline, timing, one quote."""

from __future__ import annotations

from paths import repo_root

from ai_doc.rag.ingest.pdfium import read_page_texts
from answer.cite.answer_text import (
    display_answer_parts,
    drop_cited_sentences,
    headline_needs_two_lines,
)
from answer.cite.timing import response_timing_caption
from document.preview import highlight_rects
from document.status import SAMPLE_PAGE_PREVIEW, _toggle_sample_page
from shared.page_copy import CLIENT_COPY, sample_document_line
from shared.theme import _THEME_CSS

PROJECT_ROOT = repo_root()
DEMO_DIR = PROJECT_ROOT / "apps" / "demo"
SAMPLE_NDA = PROJECT_ROOT / "docs" / "product" / "sample-nda.pdf"
ASK_JS = DEMO_DIR / "shared" / "theme" / "ask_pending.js"

CONFIDENTIAL = (
    '"Confidential Information" means any information disclosed by the Disclosing '
    'Party that has commercial value and is labeled "Confidential", including but '
    "not limited to: business plans, technical data, customer lists, financial "
    "projections, product roadmaps, pricing strategies, and marketing materials."
)
CUT_AT_LISTS = "including but not limited to: business plans, technical data, customer lists,…"


def _covered(targets: list, hits: list) -> float:
    covered = 0.0
    for target in targets:
        for hit in hits:
            covered += target.intersection_area(hit)
    return covered


def test_sample_document_chip_opens_page_1() -> None:
    """The NDA chip toggles the preview id that paints page 1."""
    assert sample_document_line(3) == CLIENT_COPY["doc_ready"].format(pages=3)
    assert "NDA · Acme Corp and Beta Labs" in sample_document_line(3)
    assert "3 pages" in sample_document_line(3)

    class _State(dict):
        def get(self, key, default=None):
            return dict.get(self, key, default)

        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError as exc:
                raise AttributeError(name) from exc

        def __setattr__(self, name, value):
            self[name] = value

    from document import status

    state = _State()
    previous = status.st.session_state
    status.st.session_state = state
    try:
        _toggle_sample_page()
        assert state["open_page_preview"] == SAMPLE_PAGE_PREVIEW
        _toggle_sample_page()
        assert state["open_page_preview"] is None
    finally:
        status.st.session_state = previous

    pages = read_page_texts(SAMPLE_NDA)
    assert len(pages) >= 1
    assert "Acme Corp" in pages[0]
    text = (DEMO_DIR / "document" / "status.py").read_text(encoding="utf-8")
    assert "painted_page(pdf_bytes, 1, " in text
    assert 'key="sample_doc_chip"' in text


def test_cut_quote_highlights_the_whole_confidential_sentence() -> None:
    """A quote cut at customer lists still covers the rest of that sentence."""
    pdf_bytes = SAMPLE_NDA.read_bytes()
    full = highlight_rects(pdf_bytes, 1, CONFIDENTIAL)
    cut = highlight_rects(pdf_bytes, 1, CUT_AT_LISTS)
    opening = highlight_rects(pdf_bytes, 1, "business plans, technical data, customer lists")
    assert full
    assert cut
    full_area = sum(rect.area() for rect in full)
    assert _covered(full, cut) + 1e-6 >= full_area * 0.9
    opening_area = sum(rect.area() for rect in opening) or 1.0
    assert sum(rect.area() for rect in cut) > opening_area * 1.4


def test_long_or_list_headline_fits_two_desktop_lines() -> None:
    long_line = (
        "business plans, technical data, customer lists, financial projections, "
        "product roadmaps, pricing strategies, and marketing materials"
    )
    assert headline_needs_two_lines(long_line)
    assert headline_needs_two_lines("- Hold all Confidential Information in strict confidence")
    assert not headline_needs_two_lines("3 years")
    rule = _THEME_CSS.split("@media (min-width: 40.01rem)", 1)[1].split("}", 2)
    block = rule[0] + rule[1]
    assert "app-answer-headline--fit" in block
    assert "-webkit-line-clamp: 2" in block
    assert "max-height: calc(1.25rem * 1.3 * 2)" in block
    assert "@media (max-width: 40rem)" not in block


def test_live_timing_matches_caption_and_page_badge_case() -> None:
    """The browser line uses the server caption, and both paint like the PAGE badge."""
    js = ASK_JS.read_text(encoding="utf-8")
    assert 'return "Answered in " + shown + "s";' in js
    assert "answered in " not in js
    assert response_timing_caption(total_ms=1500) == "Answered in 1.5s"
    assert "  s" not in response_timing_caption(total_ms=1500)
    badge = _THEME_CSS.split(".app-page-badge,", 1)[1].split("}", 1)[0]
    timing = _THEME_CSS.split("p.app-timing {", 1)[1].split("}", 1)[0]
    assert "text-transform: uppercase" in badge
    assert "text-transform: uppercase" in timing
    assert "letter-spacing: 0.04em" in badge
    assert "letter-spacing: 0.04em" in timing


def test_cited_sentence_shows_once() -> None:
    quote = "Section 4 - Term " + (
        "This Agreement shall remain in effect for a period of three (3) years "
        "from the date of signing."
    )
    answer = (
        "3 years\n\n"
        "This Agreement shall remain in effect for a period of three (3) years "
        "from the date of signing."
    )
    headline, body = display_answer_parts(answer, quote)
    assert headline == "3 years"
    assert body == ""
    assert drop_cited_sentences(CONFIDENTIAL, CUT_AT_LISTS) == ""
    kept = drop_cited_sentences(
        "The parties signed in January. " + CONFIDENTIAL,
        CUT_AT_LISTS,
    )
    assert kept == "The parties signed in January."
    short, rest = display_answer_parts("3 years\n\nThe term runs from the signing date.", quote)
    assert short == "3 years"
    assert "signing date" in rest
