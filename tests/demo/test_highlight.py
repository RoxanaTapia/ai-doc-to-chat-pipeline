"""Answer-first demo helpers: copy, preload, headline, highlight, booking."""

from __future__ import annotations

from tests.paths import repo_root

from document.preview import (
    highlight_rects,
    highlight_top_ratio,
    render_highlighted_page,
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


def _covered(targets: list, hits: list) -> float:
    covered = 0.0
    for target in targets:
        for hit in hits:
            covered += target.intersection_area(hit)
    return covered


def test_highlight_covers_the_whole_passage_when_the_string_does_not_match() -> None:
    """A heading glued on with a different dash must not highlight only the first words."""
    pdf_bytes = SAMPLE_NDA.read_bytes()
    quote = "Section 4 – Term " + SECTION_4_SENTENCE
    rects = highlight_rects(pdf_bytes, 2, quote)
    sentence = highlight_rects(pdf_bytes, 2, SECTION_4_SENTENCE)
    opening = highlight_rects(pdf_bytes, 2, " ".join(SECTION_4_SENTENCE.split()[:3]))
    assert sentence
    assert rects
    sentence_area = sum(rect.area() for rect in sentence)
    assert _covered(sentence, rects) + 1e-6 >= sentence_area * 0.9
    opening_area = sum(rect.area() for rect in opening) or 1.0
    assert sum(rect.area() for rect in rects) > opening_area * 1.5


def test_highlight_covers_section_4_sentence() -> None:
    import io

    from PIL import Image

    pdf_bytes = SAMPLE_NDA.read_bytes()
    png = render_highlighted_page(pdf_bytes, 2, SECTION_4_SENTENCE)
    assert png
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    image = Image.open(io.BytesIO(png)).convert("RGB")
    yellow = 0
    dark = 0
    for pixel in image.get_flattened_data():
        if pixel[0] > 210 and pixel[1] > 190 and pixel[2] < 200 and pixel[0] > pixel[2] + 30:
            yellow += 1
        if pixel[0] < 80 and pixel[1] < 80 and pixel[2] < 80:
            dark += 1
    assert yellow > 100
    assert dark > 50

    rects = highlight_rects(pdf_bytes, 2, SECTION_4_SENTENCE)
    assert rects
    assert max(rect.y1 - rect.y0 for rect in rects) >= 14
    ratio = highlight_top_ratio(pdf_bytes, 2, SECTION_4_SENTENCE)
    assert ratio is not None
    assert 0.25 < ratio < 0.40
