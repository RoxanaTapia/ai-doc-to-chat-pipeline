"""The demo page shell, footer, and theme."""

from __future__ import annotations

from paths import repo_root

from tour.style import _HIDE_SIDEBAR_CSS, _THEME_CSS

PROJECT_ROOT = repo_root()
DEMO_DIR = PROJECT_ROOT / "apps" / "demo"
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
    assert "--app-accent: #101E40" in _THEME_CSS
    assert "--app-ink: #101E40" in _THEME_CSS
    assert "--color-cta: #101E40" in _THEME_CSS
    assert "--color-on-cta: #FFFFFF" in _THEME_CSS
    assert "#14a3a3" not in _THEME_CSS
    assert "#0f7f80" not in _THEME_CSS
    assert "#C23E4B" not in _THEME_CSS
    assert "#c2410c" not in _THEME_CSS
    assert "183, 239, 228" not in _THEME_CSS
    assert "background: var(--color-cta)" in _THEME_CSS
    assert "color: var(--color-on-cta)" in _THEME_CSS
    assert "Bricolage" not in _THEME_CSS
    assert "--wordmark-weight: 700" in _THEME_CSS
    assert 'data-theme="dark"' in _THEME_CSS
    assert "Plus Jakarta Sans" in _THEME_CSS
    assert "IBM Plex" not in _THEME_CSS
    assert "fonts.googleapis.com" not in _THEME_CSS
    assert "app-typing__dots" in _THEME_CSS
    assert "max-width: 1120px" in _THEME_CSS
    assert 'section.main .block-container > div[data-testid="stVerticalBlock"]' in _THEME_CSS
    assert '[data-testid="column"]:has(.app-own-pdf) button' in _THEME_CSS
    assert 'div[data-testid="stVerticalBlock"]:has(.app-own-pdf) button' not in _THEME_CSS
    assert 'div[data-testid="stVerticalBlock"]:has(.app-answer-q)' not in _THEME_CSS
    assert 'div[data-testid="stVerticalBlock"]:has(.app-answer-card--refusal)' not in _THEME_CSS
    assert '[class*="st-key-answer_card_"]' in _THEME_CSS
    assert '[class*="st-key-refusal_card_"]' in _THEME_CSS
    assert '[class*="st-key-answer_card_"] .app-answer-headline' not in _THEME_CSS
    assert '[class*="st-key-refusal_card_"] .app-answer-headline' not in _THEME_CSS
    assert ".app-not-found" in _THEME_CSS
    assert "font-weight: 400" in _THEME_CSS.split(".app-not-found", 1)[1].split("}", 1)[0]
    assert "font-size: 2rem !important" not in _THEME_CSS
    assert "font-size: 1.2rem !important" not in _THEME_CSS
    assert '[class*="st-key-ask_submit"] [data-testid="stBaseButton-primary"]' in _THEME_CSS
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
    assert "max-width: 28rem" not in _THEME_CSS
    assert ".app-toolbar-mark" in _THEME_CSS
    assert "--app-header-min-height" in _THEME_CSS
    assert "--app-status-line: 1.5rem" in _THEME_CSS
    assert ".app-lock" not in _THEME_CSS
    assert "flex-wrap: nowrap" in _THEME_CSS
    assert "@media (max-width: 40rem)" in _THEME_CSS
    assert "text-overflow: ellipsis" not in _THEME_CSS
    assert ".app-status" in _THEME_CSS
    assert "white-space: normal" in _THEME_CSS
    assert "min-height: var(--app-status-line)" in _THEME_CSS
    assert "overflow: visible" in _THEME_CSS
    desktop, _, _mobile = _THEME_CSS.partition("@media (max-width: 40rem)")
    assert "flex: 1 1 100%" not in desktop
    bubble = (DEMO_DIR / "tour" / "chat" / "bubble.py").read_text(encoding="utf-8")
    assert 'class="app-answer-bubble"' in bubble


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
        "## 🔀 Two pipelines",
        "## 🛠️ How I work",
        "## ▶️ Run it yourself",
    ]
    assert "src/ai_doc/build_index.py" in text
    assert "pdf/pdf_panel.py render_document()" in text
    assert "src/ai_doc/retrieve retrieve()" in text
    assert "question/handle.py handle_question()" in text
    assert "question/retrieve.py retrieve()" in text
    assert "question/generate.py generate()" in text
    assert "src/ai_doc/generate generate()" in text
    assert "Demo question layer" in text
    assert "ingest, chunking, index, retrieve, and generate" in text
    assert "flowchart TD" in text
    assert "app.py main()" in text
    assert "tour/flow.py render_guided_demo()" in text
    assert "run_lookup()" in text
    assert "apps/demo/ask/" not in text
    assert "apps/demo/document/" not in text
    assert "answer_question" not in text
    assert "generate_answer_stream" not in text
    assert "retrieve_chunks" not in text
    assert [line for line in text.splitlines() if line.startswith("### ")] == [
        "### 🌱 My principles",
    ]
    assert "Coding assistants help me write and test." in text
    assert "ollama" not in text.lower()
    assert "local model" not in text.lower()
    assert "claude" not in text.lower()
    assert "openai" not in text.lower()
    assert "grok" not in text.lower()
    assert "ocr" not in text.lower()
    assert "\u2014" not in text
    script = (PROJECT_ROOT / "docs" / "try" / "demo-script.md").read_text(encoding="utf-8")
    assert "deleted right after processing" not in script
    assert "Request an invite" not in script
    assert "The live demo is open" in script
    assert "tap a starter question" in script.lower()
    assert "Answers stay on your server." not in script
    assert "stay on the server" not in script.lower()
    assert "offline" not in script.lower()
    assert "page citation" not in script.lower()
    assert "Message me on Upwork" in script
    story = text.split("## 🗂️ Repo structure", 1)[0].lower()
    assert "citation" not in story
    assert "sources" not in story
    client = text.split("## 🛠️ How I work", 1)[0].lower()
    assert "private" not in client
    assert "local" not in client
    assert "deleted" not in client
    assert "offline" not in client
    assert "docs/operators/running.md" not in text
    assert "docs/try/demo-script.md" in text
    assert "docs/screenshots/readme-pilot.png" in text
    assert "PyMuPDF" not in text
    assert "caddy" not in text.lower()
    example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "LLM_PROVIDER" in example
    assert "anthropic" in example
    assert "openai" in example
    assert "xai" in example
    assert "dummy" in example
    assert "anthropic (default) | openai | xai | dummy" in example
    assert (
        "Empty: generation.provider from configs/config.yaml, unless USE_DUMMY_GENERATOR=true."
        in example
    )
    assert "Empty model uses the default in configs/config.yaml." in example
    assert "ollama" not in example.lower()
    assert (
        '<img src="docs/screenshots/readme-pilot.png" '
        'alt="The question, the answer, and the marked passage on the matching page" '
        'width="560">'
    ) in text


def test_page_keeps_the_base_path_and_skips_usage_stats() -> None:
    text = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'baseUrlPath = "app"' in text
    assert "gatherUsageStats = false" in text
    # Page colour for chrome; keep secondary white so inputs stay contrasted.
    # First-paint flash is handled by deploy/first_paint/boot.css, keyed on data-theme.
    assert 'backgroundColor = "#FDF8F7"' in text
    assert 'secondaryBackgroundColor = "#FFFFFF"' in text
    assert 'primaryColor = "#101E40"' in text
    assert 'textColor = "#101E40"' in text
    assert 'font = "Plus Jakarta Sans"' in text
    assert "/app/demo-kit/fonts/plus-jakarta-sans-latin.woff2" in text
    assert "fonts.googleapis.com" not in text


def test_boot_hides_the_skeleton_on_first_paint() -> None:
    """Static boot CSS/JS must exist before Python theme CSS can load."""
    boot_css = (PROJECT_ROOT / "deploy" / "first_paint" / "boot.css").read_text(encoding="utf-8")
    boot_js = (PROJECT_ROOT / "deploy" / "first_paint" / "boot.js").read_text(encoding="utf-8")
    patcher = (PROJECT_ROOT / "deploy" / "first_paint" / "patch_index.py").read_text(
        encoding="utf-8"
    )
    dockerfile = (PROJECT_ROOT / "deploy" / "Dockerfile").read_text(encoding="utf-8")
    assert 'id="app-boot"' in boot_js or 'getElementById("app-boot")' in boot_js
    assert "Reading the contract" in patcher
    assert '[data-testid="stSkeleton"]' in boot_css
    assert "opacity: 0 !important" in boot_css
    assert "background: #FDF8F7" in boot_css
    assert "#0E1629" in boot_css
    assert 'html[data-theme="dark"]' in boot_css
    assert (
        'font-family: "Plus Jakarta Sans", ui-sans-serif, system-ui, sans-serif !important;'
        in boot_css
    )
    assert "IBM Plex" not in boot_css
    assert "fonts.googleapis.com" not in boot_css
    assert "color: #101E40" in boot_css
    assert "background: #0E1629" in boot_css
    assert "color: #FBF5F2" in boot_css
    assert "#101E40" in boot_css
    assert "#C23E4B" not in boot_css
    assert "#0E1A24" not in boot_css
    assert "font-weight: 700" in boot_css
    # Gate must ship in index.html — theme CSS arrives too late to prevent a flash.
    assert "visibility: hidden" in boot_css
    assert 'body:has([data-testid="stHeading"] h1)' in boot_css
    assert ':has([data-testid="stTextInput"] input)' in boot_css
    assert ":has(.app-status--ready)" in boot_css
    assert "python deploy/first_paint/patch_index.py" in dockerfile
    assert "deploy/start/warm_start.py" in dockerfile
    assert "deploy/first_paint/" in dockerfile
    assert "vendor/demo-kit/" in dockerfile
    assert "deploy/operator_mark/" in dockerfile
    assert "apps/demo/app.py" in dockerfile
    assert "COPY apps/demo/ apps/demo/" in dockerfile
    # Follow-up busy (#207) must not ride this first-load patch.
    assert "app-ask-pending" not in boot_css
    assert "app-ask-pending" not in boot_js


def test_ask_pending_ships_via_theme_and_st_html() -> None:
    """#207 ask-pending CSS/JS load through the app, not the first-load index patch."""
    from tour.style import _THEME_CSS, ask_pending_source

    theme = (DEMO_DIR / "tour" / "style" / "inject.py").read_text(encoding="utf-8")
    ask_js = ask_pending_source()
    assert "app-ask-pending" in _THEME_CSS
    assert "var(--app-doc-answering)" in _THEME_CSS
    assert "unsafe_allow_javascript=True" in theme
    assert "app-ask-pending" in ask_js
    assert "inject_ask_pending_client" in theme
    assert "generated/theme.css" in theme
    assert "generated/chat-waiting.js" in theme


def test_readme_hero_shows_the_answer_and_the_marked_page() -> None:
    from PIL import Image

    hero = Image.open(SCREENSHOTS / "readme-pilot.png").convert("RGB")
    width, height = hero.size
    assert (width, height) == (1396, 558)
    highlight_hits = 0
    for y in range(0, height, 3):
        for x in range(0, width, 3):
            red, green, blue = hero.getpixel((x, y))
            if red > 220 and green > 180 and blue < 120:
                highlight_hits += 1
    assert highlight_hits > 8, "hero should show the marked passage"


def test_tour_hero_uses_blush_navy_and_has_no_teal() -> None:
    from PIL import Image

    hero = Image.open(DEMO_DIR / "static" / "hero.jpg").convert("RGB")
    teal_hits = 0
    navy_hits = 0
    blush_hits = 0
    width, height = hero.size
    for y in range(0, height, 4):
        for x in range(0, width, 4):
            red, green, blue = hero.getpixel((x, y))
            # Teal and mint are chromatic: green sits well above red and near blue.
            # Cool slate in the skyline can look slightly blue-green without being teal.
            if green > red + 24 and blue > red + 16 and green > 120 and abs(green - blue) <= 30:
                teal_hits += 1
            if red < 50 and green < 70 and 40 < blue < 110:
                navy_hits += 1
            if red > 230 and green > 220 and blue > 215 and red >= green:
                blush_hits += 1
    assert teal_hits == 0, "tour illustration still has teal pixels"
    assert navy_hits > 20, "tour illustration should use midnight navy"
    assert blush_hits > 20, "tour illustration should use the blush ground"
    assert (width, height) == (1152, 864)
    top_left = hero.getpixel((2, 2))
    assert top_left[0] >= 245 and top_left[1] >= 220 and top_left[2] >= 215


def test_tour_story_illustration_covers_the_card() -> None:
    """The story art fills the right-hand card, with no inset rectangle."""
    frame = _THEME_CSS.split(".app-hero__frame {", 1)[1].split("}", 1)[0]
    art = _THEME_CSS.split(".app-hero__art {", 1)[1].split("}", 1)[0]
    card = _THEME_CSS.split(
        '[data-testid="stHorizontalBlock"]:has(.app-story) > div:last-child {', 1
    )[1].split("}", 1)[0]
    assert "inset: 0" in frame
    assert "width: 100%" in frame
    assert "height: 100%" in frame
    assert "border-radius: inherit" in frame
    assert "object-fit: cover" in art
    assert "object-position: center bottom" in art
    assert "object-fit: fill" not in art
    assert "background-size: 100% 100%" not in _THEME_CSS
    assert "width: 494px" not in _THEME_CSS
    assert "overflow: hidden" in frame
    assert "border-radius: 16px" in card
    act = _THEME_CSS.split(
        '[data-testid="stHorizontalBlock"]:has(.app-story) [class*="st-key-act_"]', 1
    )[1].split("}", 1)[0]
    assert "padding: 0" in act
    assert "height: 0" in act
    dark_art = _THEME_CSS.split('html[data-theme="dark"] .app-hero__art {', 1)[1].split("}", 1)[0]
    assert "opacity:" in dark_art
    assert "brightness(" in dark_art


def test_story_hero_url_includes_content_hash(stub_env) -> None:
    import hashlib
    import re

    import session_page as page
    from streamlit.testing.v1 import AppTest

    from tour.screens.story import _HERO, _HERO_URL, _hero_url

    digest = hashlib.sha256(_HERO.read_bytes()).hexdigest()[:10]
    assert re.fullmatch(r"[0-9a-f]{10}", digest)
    expected = f"hero.jpg?v={digest}"
    assert _HERO_URL.endswith(expected)
    missing = DEMO_DIR / "static" / "missing-hero.jpg"
    assert _hero_url(missing) == _HERO_URL.split("?", 1)[0]

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception
    blob = page.markdown_blob(at)
    assert 'class="app-hero__art"' in blob
    assert expected in blob
