"""Polish for the sample recording: chip, highlight, headline, timing, one quote."""

from __future__ import annotations

from paths import repo_root

from ai_doc.rag.ingest.pdfium import read_page_texts
from answer.cite.answer_text import (
    detach_sentence_after_list,
    display_answer_parts,
    sources_the_answer_uses,
)
from answer.cite.timing import live_timing_html, response_timing_caption
from document.preview import highlight_rects
from document.status import _toggle_sample_page
from setup.session_keys import SAMPLE_PAGE_PREVIEW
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
    assert "NDA · Acme Corp × Beta Labs" in sample_document_line(3)
    assert "Sample" == CLIENT_COPY["sample_tag"]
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
    sheet = (DEMO_DIR / "answer" / "cite" / "proof_panel.py").read_text(encoding="utf-8")
    assert 'key="sample_doc_chip"' in text
    assert 'key="page_sheet"' in sheet
    assert "doc_thumb_" not in sheet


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


def test_long_first_sentence_stays_in_the_body() -> None:
    """A long first sentence is body text. A short fact is still the headline."""
    long_line = (
        "Confidential information is any information with commercial value labeled "
        '"Confidential", or understood by a reasonable person to be so.'
    )
    assert len(long_line) > 60
    headline, body = display_answer_parts(long_line + "\n\nThe list follows.")
    assert headline == ""
    assert long_line in body
    assert "The list follows." in body
    assert "..." not in body
    assert "…" not in body
    assert "-webkit-line-clamp" not in _THEME_CSS
    assert "line-clamp:" not in _THEME_CSS
    assert (
        ".app-answer-headline"
        not in (
            (DEMO_DIR / "answer" / "cite" / "sources_panel.py")
            .read_text(encoding="utf-8")
            .split("def _paint_answer_body", 1)[1]
            .split("def _render_inline_sources", 1)[0]
        )
    )
    short, rest = display_answer_parts("3 years\n\nThe term runs from the signing date.")
    assert short == ""
    assert rest.startswith("3 years")
    assert "signing date" in rest


def test_live_timing_matches_caption_and_page_badge_case() -> None:
    """The browser line uses the server caption, and both paint like the PAGE badge."""
    js = ASK_JS.read_text(encoding="utf-8")
    assert 'return "Answered in " + shown + "s";' in js
    assert "answered in " not in js
    assert 'unit.className = "app-timing__unit"' in js
    assert "<" not in js
    assert response_timing_caption(total_ms=1500) == "Answered in 1.5s"
    assert "  s" not in response_timing_caption(total_ms=1500)
    marked = live_timing_html("How long?", "Answered in 22.4s")
    assert "Answered in 22.4" in marked
    assert '<span class="app-timing__unit">s</span>' in marked
    badge = _THEME_CSS.split(".app-page-badge,", 1)[1].split("}", 1)[0]
    timing = _THEME_CSS.split("p.app-timing {", 1)[1].split("}", 1)[0]
    unit = _THEME_CSS.split(".app-timing__unit {", 1)[1].split("}", 1)[0]
    assert "text-transform: uppercase" in badge
    assert "text-transform: uppercase" in timing
    assert "text-transform: lowercase" in unit
    assert "letter-spacing: 0.04em" in badge
    assert "letter-spacing: 0.04em" in timing


def test_explanation_stays_when_it_matches_the_quote() -> None:
    """A short fact plus a sentence identical to the quote both stay in the body."""
    sentence = (
        "This Agreement shall remain in effect for a period of three (3) years "
        "from the date of signing."
    )
    quote = "Section 4 - Term " + sentence
    headline, body = display_answer_parts(f"3 years.\n\n{sentence}", quote)
    assert headline == ""
    assert body.startswith("3 years.")
    assert sentence in body
    assert "app-answer-headline" not in body
    fuller = f"3 years\n\nThe term runs from the signing date.\n\n{sentence}"
    _, plain = display_answer_parts(fuller, quote)
    assert plain.startswith("3 years")
    assert "signing date" in plain
    assert sentence in plain
    _, definition = display_answer_parts(CONFIDENTIAL, CUT_AT_LISTS)
    assert definition == CONFIDENTIAL


def test_short_fact_plus_identical_quote_renders_both() -> None:
    """The answer never shrinks to the short fact when the next sentence is the quote."""
    sentence = (
        "This Agreement shall remain in effect for a period of three (3) years "
        "from the date of signing."
    )
    headline, body = display_answer_parts(f"3 years. {sentence}", sentence)
    assert headline == ""
    assert body == f"3 years. {sentence}"


def test_short_opening_fact_stays_in_the_body() -> None:
    """A short first sentence stays, even when the quote repeats its words."""
    quote = (
        "Section 4 - Term This Agreement shall remain in effect for a period of "
        "three (3) years from the date of signing."
    )
    raw = (
        "3 years.\n\n"
        "The Agreement remains in effect for this period, and the obligations "
        "of confidentiality survive termination."
    )
    headline, body = display_answer_parts(raw, quote)
    assert headline == ""
    assert body.startswith("3 years.")
    assert "survive termination" in body
    longer = (
        "Three (3) years from the date of signing.\n\n"
        "The Agreement remains in effect for this period, and the obligations "
        "of confidentiality survive termination."
    )
    _, kept = display_answer_parts(longer, quote)
    assert kept.startswith("Three (3) years from the date of signing.")
    assert "this period" in kept


def test_card_hides_a_source_the_answer_does_not_use() -> None:
    """Section 4 stays. Section 8, which the answer never uses, goes."""
    answer = (
        "3 years. The Agreement remains in effect for three years from signing, "
        "and confidentiality survives termination."
    )
    term = {
        "page": 2,
        "section": "4",
        "preview": (
            "Section 4 - Term This Agreement shall remain in effect for a period "
            "of three (3) years from the date of signing. The obligations of "
            "confidentiality shall survive termination."
        ),
    }
    entire = {
        "page": 3,
        "section": "8",
        "preview": (
            "Section 8 - Entire Agreement This Agreement constitutes the entire "
            "understanding between the parties and supersedes all prior agreements."
        ),
    }
    shown = sources_the_answer_uses([term, entire], answer)
    assert shown == [term]
    assert sources_the_answer_uses([entire], "The signing date is 1 January.") == [entire]


def test_last_bullet_does_not_swallow_the_next_sentence() -> None:
    glued = (
        "- business plans\n"
        "- technical data\n"
        "- customer lists\n"
        "- financial projections\n"
        "- product roadmaps\n"
        "- pricing strategies\n"
        "- marketing materials Information is deemed confidential if marked as such "
        "or understood by a reasonable person to be so."
    )
    split = detach_sentence_after_list(glued)
    assert split.endswith(
        "- marketing materials\n\n"
        "Information is deemed confidential if marked as such "
        "or understood by a reasonable person to be so."
    )
    long_line = (
        "Confidential information is any information with commercial value labeled "
        '"Confidential", or understood by a reasonable person to be so.'
    )
    headline, body = display_answer_parts(long_line + "\n\n" + glued)
    assert headline == ""
    assert long_line in body
    assert "marketing materials Information is deemed" not in body
    assert "\n\nInformation is deemed confidential" in body


DEEMED = (
    "Information is deemed confidential if marked as such "
    "or understood by a reasonable person to be so."
)


def test_highlight_covers_every_sentence_the_answer_uses() -> None:
    """The definition and the next sentence the answer uses are both marked."""
    pdf_bytes = SAMPLE_NDA.read_bytes()
    answer = (
        'Any information with commercial value labeled "Confidential" or reasonably...\n\n'
        "- marketing materials\n\n" + DEEMED
    )
    both = highlight_rects(pdf_bytes, 1, CUT_AT_LISTS, answer)
    definition = highlight_rects(pdf_bytes, 1, CONFIDENTIAL)
    follow = highlight_rects(pdf_bytes, 1, DEEMED)
    title = highlight_rects(pdf_bytes, 1, "Section 1 - Definition of Confidential Information")
    assert definition and follow and both
    assert _covered(definition, both) + 1e-6 >= sum(rect.area() for rect in definition) * 0.9
    assert _covered(follow, both) + 1e-6 >= sum(rect.area() for rect in follow) * 0.9
    if title:
        title_area = sum(rect.area() for rect in title) or 1.0
        assert _covered(title, both) < title_area * 0.35
