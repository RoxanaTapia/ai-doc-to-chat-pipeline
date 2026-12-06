"""Answer-first demo helpers: copy, preload, headline, highlight, booking."""

from __future__ import annotations

from tests.paths import repo_root

from shared.theme import _HIDE_SIDEBAR_CSS, _THEME_CSS

PROJECT_ROOT = repo_root()
DEMO_DIR = PROJECT_ROOT / "apps" / "demo"
PAGE_BG = (247, 247, 245)  # --app-bg / --app-paper
BEIGE_BG = (251, 246, 238)  # --app-warn-bg
INK = (26, 31, 36)  # --app-ink
BROWN = (107, 83, 48)  # --app-warn
SCREENSHOTS = PROJECT_ROOT / "docs" / "screenshots"

SECTION_4_SENTENCE = (
    "This Agreement shall remain in effect for a period of three (3) years "
    "from the date of signing."
)
GOVERNING_LAW_QUOTE = (
    "This Agreement shall be governed by the laws of Spain. "
    "Any dispute arising hereunder shall be resolved exclusively in the courts of Madrid."
)

SAMPLE_NDA = PROJECT_ROOT / "docs" / "product" / "sample-nda.pdf"


def test_theme_hides_sidebar_and_keeps_one_accent() -> None:
    assert '[data-testid="stSidebar"]' in _HIDE_SIDEBAR_CSS
    assert "--app-accent: #9d174d" in _THEME_CSS
    assert "--app-accent: #a3134e" in _THEME_CSS
    assert 'data-theme="dark"' in _THEME_CSS
    assert "Plus Jakarta Sans" in _THEME_CSS
    assert "IBM Plex" not in _THEME_CSS
    assert "fonts.googleapis.com" not in _THEME_CSS
    assert "app-typing-dots" in _THEME_CSS
    assert "max-width: 860px" in _THEME_CSS
    assert "0.72rem" not in _THEME_CSS
    assert "0.78rem" not in _THEME_CSS
    assert "0.82rem" not in _THEME_CSS
    assert 'section.main .block-container > div[data-testid="stVerticalBlock"]' in _THEME_CSS
    assert '[data-testid="column"]:has(.app-own-pdf) button' in _THEME_CSS
    assert 'div[data-testid="stVerticalBlock"]:has(.app-own-pdf) button' not in _THEME_CSS
    assert 'div[data-testid="stVerticalBlock"]:has(.app-answer-q)' not in _THEME_CSS
    assert 'div[data-testid="stVerticalBlock"]:has(.app-answer-card--refusal)' not in _THEME_CSS
    assert '[class*="st-key-answer_card_"]' in _THEME_CSS
    assert '[class*="st-key-refusal_card_"]' in _THEME_CSS
    assert '[class*="st-key-answer_card_"] .app-answer-headline' in _THEME_CSS
    assert '[class*="st-key-refusal_card_"] .app-answer-headline' in _THEME_CSS
    assert "font-size: 2rem !important" in _THEME_CSS
    assert "font-size: 1.2rem !important" in _THEME_CSS
    assert '[class*="st-key-ask_submit"] button' in _THEME_CSS
    assert '[class*="st-key-chip_"] button' in _THEME_CSS
    assert ".app-chips-reserve" in _THEME_CSS
    assert 'div[data-testid="stVerticalBlock"]:has(.app-chip-mark)' in _THEME_CSS
    assert "min-height: 11rem" in _THEME_CSS
    # First-paint chip flash is fixed by deferring chip widgets, not a CSS :has gate.
    assert ".app-chips-label.app-chip-mark" not in _THEME_CSS
    assert 'body:has([data-testid="stHeading"] h1):has([data-testid="stTextInput"] input)' not in (
        _THEME_CSS
    )
    assert '[data-testid="stMain"] [data-testid="stSkeleton"]' in _THEME_CSS
    assert ".stSkeleton" in _THEME_CSS
    assert "opacity: 0 !important" in _THEME_CSS
    assert '[data-testid="InputInstructions"]' in _THEME_CSS
    assert (
        'div[data-testid="stVerticalBlock"]:has(.app-ask-mark) [data-testid="InputInstructions"]'
    ) in _THEME_CSS
    assert "max-width: 28rem" not in _THEME_CSS
    assert ".app-lock__line" in _THEME_CSS
    assert ".app-toolbar-mark" in _THEME_CSS
    assert "--app-header-min-height" in _THEME_CSS
    assert "--app-status-line: 1.5rem" in _THEME_CSS
    assert "opening the note must not grow the header row" in _THEME_CSS
    assert "Anchored to the lock summary" in _THEME_CSS
    assert "--app-lock-note-clearance" in _THEME_CSS
    assert (
        '[data-testid="stHorizontalBlock"]:has(.app-lock[open]) {\n'
        "  margin-bottom: var(--app-lock-note-clearance);\n"
        "}"
    ) in _THEME_CSS
    assert (
        '[data-testid="stHorizontalBlock"]:has(.app-lock[open]) .app-lock {\n'
        "  position: relative !important;\n"
        "}"
    ) in _THEME_CSS
    assert "flex-wrap: nowrap !important" in _THEME_CSS
    assert "@media (max-width: 40rem)" in _THEME_CSS
    assert ".app-lock__line {\n  position: absolute;" in _THEME_CSS
    assert "max-width: min(36rem, calc(100vw - 2.5rem))" in _THEME_CSS
    assert "position: static !important" in _THEME_CSS
    assert "text-overflow: ellipsis" not in _THEME_CSS
    assert ".app-status {\n  display: block;" in _THEME_CSS
    assert "white-space: normal" in _THEME_CSS
    assert "min-height: var(--app-status-line)" in _THEME_CSS
    assert "overflow: hidden !important" not in _THEME_CSS
    assert "overflow: visible;" in _THEME_CSS
    desktop, _, mobile = _THEME_CSS.partition("@media (max-width: 40rem)")
    assert "flex: 1 1 100%" not in desktop
    assert "margin-bottom: var(--app-lock-note-clearance)" in desktop
    assert (
        '[data-testid="stHorizontalBlock"]:has(.app-lock[open]) .app-lock {\n'
        "  position: relative !important;\n"
        "}"
    ) in desktop
    assert ".app-lock[open] {\n    display: block;\n    width: 100%;\n  }" in mobile
    assert "position: static;" in mobile
    assert (
        '[data-testid="stHorizontalBlock"]:has(.app-lock[open]) .app-lock {\n'
        "    position: static !important;\n"
        "  }"
    ) in mobile
    assert "flex: 1 1 100% !important" in mobile
    assert "never an overlay that covers status / own-PDF" in mobile
    assert (
        '[data-testid="stHorizontalBlock"]:has(.app-lock[open]) {\n    margin-bottom: 0;\n  }'
    ) in mobile
    text = (DEMO_DIR / "answer" / "cite" / "sources_panel.py").read_text(encoding="utf-8")
    assert 'st.container(key=f"{card_kind}_{card_key}")' in text
    assert 'card_kind = "refusal_card" if is_refusal else "answer_card"' in text


def test_readme_hosted_wording_does_not_overclaim() -> None:
    text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert text.startswith("# PDF Q&A\n")
    assert "Ask a question about a PDF and see the matching page beside the answer." in text
    assert "Only the writing step calls hosted AI" in text
    assert "This isn't in the document, so I won't guess." in text
    assert "I can't find that" not in text
    assert "with page citations" not in text.lower()
    assert "Every answer cites the page it used." not in text
    assert "On your own server, it can run fully offline with a local model." not in text
    assert "stay on this server" not in text.lower()
    assert "on your server" not in text.lower()
    assert "offline" not in text.lower()
    assert "on infrastructure you control" not in text
    assert "processed in memory and never stored" not in text
    assert "# Private PDF Q&A" not in text
    assert "**On-server embeddings**" not in text
    assert "**Private embeddings**" not in text
    assert "OLLAMA_MODEL" not in text
    assert "PyMuPDF" not in text
    heading = text.split("\n", 1)[0].lower()
    assert "private" not in heading
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert headings == [
        "## 🧩 The problem",
        "## 🗂️ Repo structure",
        "## 🛠️ How I work",
        "## ▶️ Run it yourself",
    ]
    assert [line for line in text.splitlines() if line.startswith("### ")] == [
        "### 🌱 My principles",
    ]
    assert "ollama" not in text.lower()
    assert "local model" not in text.lower()
    script = (PROJECT_ROOT / "docs" / "product" / "demo-script.md").read_text(encoding="utf-8")
    assert "deleted right after processing" not in script
    assert "tap a starter question" in script
    assert "Answers stay on your server." not in script
    assert "stay on the server" not in script.lower()
    assert "offline" not in script.lower()
    assert "page citation" not in script.lower()
    story = text.split("## 🗂️ Repo structure", 1)[0].lower()
    assert "citation" not in story
    assert "sources" not in story
    client = text.split("## 🛠️ How I work", 1)[0].lower()
    assert "private" not in client
    assert "local" not in client
    assert "deleted" not in client
    assert "offline" not in client
    produced = (PROJECT_ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    assert "assets/aidoc_architecture.png" in produced
    assert "pypdfium2" in produced
    assert "PyMuPDF" not in produced
    assert "RRF" in produced
    assert "bge-reranker" in produced
    assert "caddy" not in produced.lower()
    running = (PROJECT_ROOT / "docs" / "operators" / "running.md").read_text(encoding="utf-8")
    assert "LLM_PROVIDER" in running
    assert "`anthropic`" in running
    assert "`openai`" in running
    assert "`xai`" in running
    assert "Claude Haiku 4.5" in running
    assert "GPT-4.1 mini" in running
    assert "Grok 4.7" in running
    assert "ollama" not in running.lower()
    assert (PROJECT_ROOT / "docs" / "assets" / "aidoc_architecture.png").is_file()


def test_streamlit_keeps_base_path_and_no_usage_stats() -> None:
    text = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'baseUrlPath = "app"' in text
    assert "gatherUsageStats = false" in text
    # Page colour for chrome; keep secondary white so inputs stay contrasted.
    # First-paint flash is handled by deploy/streamlit_boot.css, keyed on data-theme.
    assert 'backgroundColor = "#f8f4f9"' in text
    assert 'secondaryBackgroundColor = "#ffffff"' in text
    assert 'primaryColor = "#9d174d"' in text
    assert 'textColor = "#1c1024"' in text
    assert 'font = "Plus Jakarta Sans"' in text
    assert "/app/demo-kit/fonts/plus-jakarta-sans-latin.woff2" in text
    assert "fonts.googleapis.com" not in text


def test_streamlit_boot_patch_covers_first_paint() -> None:
    """Static boot CSS/JS must exist before Python theme CSS can load."""
    boot_css = (PROJECT_ROOT / "deploy" / "streamlit_boot.css").read_text(encoding="utf-8")
    boot_js = (PROJECT_ROOT / "deploy" / "streamlit_boot.js").read_text(encoding="utf-8")
    patcher = (PROJECT_ROOT / "deploy" / "patch_streamlit_index.py").read_text(encoding="utf-8")
    dockerfile = (PROJECT_ROOT / "deploy" / "Dockerfile").read_text(encoding="utf-8")
    assert 'id="app-boot"' in boot_js or 'getElementById("app-boot")' in boot_js
    assert "Reading the contract" in patcher
    assert '[data-testid="stSkeleton"]' in boot_css
    assert "opacity: 0 !important" in boot_css
    assert "background: #f8f4f9" in boot_css
    assert "#14061f" in boot_css
    assert 'html[data-theme="dark"]' in boot_css
    assert (
        'font-family: "Plus Jakarta Sans", ui-sans-serif, system-ui, sans-serif !important;'
        in boot_css
    )
    assert "IBM Plex" not in boot_css
    assert "fonts.googleapis.com" not in boot_css
    assert "color: #9d174d" in boot_css
    assert "background: #14061f" in boot_css
    assert "color: #f7a8c6" in boot_css
    # Gate must ship in index.html — theme CSS arrives too late to prevent a flash.
    assert "visibility: hidden" in boot_css
    assert 'body:has([data-testid="stHeading"] h1)' in boot_css
    assert ':has([data-testid="stTextInput"] input)' in boot_css
    assert ":has(.app-status--ready)" in boot_css
    assert "python deploy/patch_streamlit_index.py" in dockerfile
    assert "deploy/warm_start.py" in dockerfile
    assert "deploy/streamlit_boot.css" in dockerfile
    assert "vendor/demo-kit/" in dockerfile
    assert "deploy/ai_doc_ops.py" in dockerfile
    assert "apps/demo/app.py" in dockerfile
    assert "COPY apps/demo/ apps/demo/" in dockerfile
    # Follow-up busy (#207) must not ride this first-load patch.
    assert "app-ask-pending" not in boot_css
    assert "app-ask-pending" not in boot_js


def test_ask_pending_ships_via_theme_and_st_html() -> None:
    """#207 ask-pending CSS/JS load through the app, not the first-load index patch."""
    from shared.theme import _THEME_CSS

    theme = (DEMO_DIR / "shared" / "theme" / "__init__.py").read_text(encoding="utf-8")
    ask_js = (DEMO_DIR / "shared" / "theme" / "ask_pending.js").read_text(encoding="utf-8")
    assert "app-ask-pending" in _THEME_CSS
    assert "var(--app-doc-answering)" in _THEME_CSS
    assert "unsafe_allow_javascript=True" in theme
    assert "app-ask-pending" in ask_js
    assert "inject_ask_pending_client" in theme


def _dist(pixel: tuple[int, ...], target: tuple[int, int, int]) -> int:
    return sum((int(pixel[i]) - target[i]) ** 2 for i in range(3))


def _closer_to(pixel: tuple[int, ...], a: tuple[int, int, int], b: tuple[int, int, int]) -> bool:
    return _dist(pixel, a) < _dist(pixel, b)


def test_storyboard_stills_keep_page_grey_and_ink_headlines() -> None:
    from PIL import Image

    page = Image.open(SCREENSHOTS / "05-page-and-privacy.png").convert("RGB")
    # Title sits on the page, not inside a refusal panel. Sample the band
    # behind "Ask your document" (upper third, content column).
    width, height = page.size
    samples = []
    for y in range(int(height * 0.06), int(height * 0.16), 4):
        for x in range(int(width * 0.08), int(width * 0.22), 6):
            pixel = page.getpixel((x, y))
            if pixel[0] + pixel[1] + pixel[2] > 680:
                samples.append(pixel)
    assert samples, "expected light page pixels behind the title"
    beige_hits = sum(1 for pixel in samples if _closer_to(pixel, BEIGE_BG, PAGE_BG))
    assert beige_hits * 4 < len(samples), "still 05 page background leaked beige"

    term = Image.open(SCREENSHOTS / "02-term-answer.png").convert("RGB")
    tw, th = term.size
    dark = []
    for y in range(int(th * 0.16), int(th * 0.38), 2):
        for x in range(int(tw * 0.06), int(tw * 0.28), 2):
            pixel = term.getpixel((x, y))
            if pixel[0] + pixel[1] + pixel[2] < 180:
                dark.append(pixel)
    assert dark, "expected headline pixels in still 02"
    brown_hits = sum(1 for pixel in dark if _closer_to(pixel, BROWN, INK))
    assert brown_hits * 4 < len(dark), "still 02 answer headline rendered brown"

    answer_h = _headline_ink_height(term, top_frac=0.12, bottom_frac=0.48)
    refusal = Image.open(SCREENSHOTS / "03-not-in-document.png").convert("RGB")
    refusal_h = _headline_ink_height(refusal, top_frac=0.18, bottom_frac=0.72)
    assert answer_h > refusal_h, (
        f"answer headline should be larger than refusal ({answer_h}px vs {refusal_h}px)"
    )


def _headline_ink_height(
    image,
    *,
    top_frac: float,
    bottom_frac: float,
    luma_max: int = 200,
) -> int:
    """Tallest dark-ink run in the headline band of a card still."""
    width, height = image.size
    ys: list[int] = []
    for y in range(int(height * top_frac), int(height * bottom_frac)):
        for x in range(int(width * 0.05), int(width * 0.72)):
            pixel = image.getpixel((x, y))
            if pixel[0] + pixel[1] + pixel[2] < luma_max:
                ys.append(y)
                break
    if not ys:
        return 0
    return max(ys) - min(ys) + 1
