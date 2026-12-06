"""Answer-first demo helpers: copy, preload, headline, highlight, booking."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DEMO_DIR = PROJECT_ROOT / "apps" / "demo"
for _folder in (DEMO_DIR, SRC_DIR):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

from ai_doc.rag.chunk_type import Chunk  # noqa: E402
from ai_doc.rag.citations import INSUFFICIENT_CONTEXT_ANSWER, is_insufficient_answer  # noqa: E402
from ai_doc.rag.ingest import page_text_counts  # noqa: E402
from answer.cite.answer_text import (  # noqa: E402
    display_answer_parts,
    split_answer_headline,
    strip_headline_markup,
)
from answer.cite.timing import format_elapsed_ms, response_timing_caption  # noqa: E402
from answer.generate import anthropic_user_reason  # noqa: E402
from document.preview import (  # noqa: E402
    highlight_rects,
    highlight_top_ratio,
    page_index,
    render_highlighted_page,
)
from shared.page_chrome import client_footer_html, request_is_operator  # noqa: E402
from shared.page_copy import (  # noqa: E402
    BOOKING_URL_ENV,
    CLIENT_COPY,
    STARTER_CHIPS,
    booking_cta,
    booking_url,
    checked_all_pages_note,
    privacy_badge_for_provider,
    privacy_line_for_provider,
    sample_preload_error_copy,
    should_preload_sample,
    should_show_booking,
    should_show_starter_chips,
)
from shared.theme import _HIDE_SIDEBAR_CSS, _THEME_CSS  # noqa: E402

SECTION_4_SENTENCE = (
    "This Agreement shall remain in effect for a period of three (3) years "
    "from the date of signing."
)
GOVERNING_LAW_QUOTE = (
    "This Agreement shall be governed by the laws of Spain. "
    "Any dispute arising hereunder shall be resolved exclusively in the courts of Madrid."
)

SAMPLE_NDA = PROJECT_ROOT / "docs" / "product" / "sample-nda.pdf"


def _demo_text(*names: str) -> str:
    """Source of the named demo modules, joined in paint order."""
    return "\n".join((DEMO_DIR / name).read_text(encoding="utf-8") for name in names)


def test_hero_is_one_subtitle() -> None:
    assert CLIENT_COPY["hero_title"] == "Read before you sign"
    assert CLIENT_COPY["hero_lead"] == (
        "Beta Labs has an NDA from Acme Corp the night before a kickoff. "
        "Tap a question. Each answer shows the page it came from, and how long it took."
    )
    assert "\u2014" not in CLIENT_COPY["hero_lead"]
    assert "TTL" not in CLIENT_COPY["hero_lead"]
    assert "simulation" not in CLIENT_COPY["hero_lead"].lower()
    assert not CLIENT_COPY["hero_kicker"]


_CASE_PAGE = "https://roxanatapia.dev/cases/pdf-chat"
_BOOKING_PAGE = (
    "https://calendar.google.com/calendar/appointments/schedules/"
    "AcZssZ3r5LJ7bPLsMMNRH2fcH9DkzDNTf8oA8XIg0NX9aNpoKezPGMN2Z2OTD-baqG9XoB5vfehzJnzt?gv=true"
)


def _footer_anchor(markup: str, label: str) -> str:
    """The opening tag of the footer link whose text is ``label``."""
    start = markup.find(f">{label}</a>")
    assert start != -1, label
    open_at = markup.rfind("<a", 0, start)
    assert open_at != -1, label
    return markup[open_at:start]


def test_client_footer_is_the_kit_footer() -> None:
    html = client_footer_html("Claude · Claude Haiku 4.5")
    built = _footer_anchor(html, "Built by Roxana Tapia")
    how = _footer_anchor(html, "How it's built")
    book = _footer_anchor(html, "Book a call")
    assert 'href="https://roxanatapia.dev/"' in built
    assert f'href="{_CASE_PAGE}"' in how
    assert "/cases/pdf-chat" in how
    assert "target=" not in how
    assert f'href="{_BOOKING_PAGE}"' in book
    assert 'target="_blank"' in book
    assert 'rel="noopener noreferrer"' in book
    assert "<details" not in html
    assert "Claude · Claude Haiku 4.5" in html
    assert "Exit demo" not in html
    assert "fonts.googleapis.com" not in html
    theme = (DEMO_DIR / "shared" / "theme" / "theme.css").read_text(encoding="utf-8")
    assert "footer.dk-footer" in theme
    assert "visibility: visible !important" in theme
    assert "text-decoration: none !important" in theme
    app = (DEMO_DIR / "app.py").read_text(encoding="utf-8")
    assert "page_icon=str(_FAVICON)" in app
    assert 'vendor" / "demo-kit" / "favicon-32.png"' in app or "favicon-32.png" in app


def test_timing_caption_formats_sub_second() -> None:
    """Sub-second look-ups keep two decimals; refusals hide timing in the card."""
    assert format_elapsed_ms(32) == "0.03s"
    assert format_elapsed_ms(90) == "0.09s"
    assert format_elapsed_ms(100) == "0.1s"
    assert format_elapsed_ms(1500) == "1.5s"
    assert response_timing_caption(total_ms=32.0) == "Answered in 0.03s"
    assert "0.0s" not in response_timing_caption(total_ms=32.0)
    assert "0.0s" not in response_timing_caption(total_ms=90.0)


def _hosted_privacy(vendor: str) -> str:
    return (
        "Your PDF and search stay on this server for this browser session; "
        "only the few passages needed for an answer are sent to a hosted model "
        f"({vendor}). Cleared when you leave or reset."
    )


def test_privacy_wording_matches_session_lifetime() -> None:
    """Pin the visitor lines so they cannot claim a delete the code does not do."""
    anthropic = privacy_line_for_provider("anthropic")
    openai = privacy_line_for_provider("openai")
    xai = privacy_line_for_provider("xai")
    dummy = privacy_line_for_provider("dummy")
    assert anthropic == _hosted_privacy("Anthropic")
    assert openai == _hosted_privacy("OpenAI")
    assert xai == _hosted_privacy("xAI")
    assert dummy == (
        "Your PDF is kept only for this browser session, and cleared when you leave or reset."
    )
    for line in (anthropic, openai, xai, dummy):
        assert "deleted" not in line.lower()
        assert "dsgvo" not in line.lower()
        assert "gdpr" not in line.lower()
    assert "never leave" not in anthropic
    assert "OpenAI" not in anthropic
    assert "Anthropic" not in openai
    assert "passages" not in dummy


def test_anthropic_badge_never_says_private_local_or_offline() -> None:
    label = privacy_badge_for_provider("anthropic")
    assert label == "How your data is handled"
    lowered = label.lower()
    assert "private" not in lowered
    assert "local" not in lowered
    assert "offline" not in lowered
    assert privacy_badge_for_provider("dummy") == label
    assert privacy_badge_for_provider("openai") == label
    assert privacy_badge_for_provider("xai") == label


def test_anthropic_chat_hides_raw_provider_error(caplog) -> None:
    """The live banner used to quote the API body. Log it, don't show it.

    OpenAI and xAI still send temperature, and every hosted provider shares
    this mapper, so a temperature 400 still becomes this sentence.
    """
    exc = RuntimeError(
        "Anthropic generation unavailable: Error code: 400 - "
        "{'type': 'error', 'error': {'type': 'invalid_request_error', "
        "'message': 'temperature: Extra inputs are not permitted'}}"
    )
    with caplog.at_level(logging.WARNING, logger="answer.generate.errors"):
        reason = anthropic_user_reason(exc)
    assert reason == "The answer service could not use these settings. Please try again."
    assert "Extra inputs are not permitted" not in reason
    assert "Anthropic error:" not in reason
    assert "temperature: Extra inputs are not permitted" in caplog.text

    other = anthropic_user_reason(RuntimeError("provider blew up with secret detail"))
    assert other == "Could not generate an Anthropic answer right now."
    assert "secret" not in other


def test_refusal_sentinel_is_unchanged() -> None:
    assert INSUFFICIENT_CONTEXT_ANSWER == (
        "This isn't in the document, so I won't guess. Ask about something it covers."
    )
    assert is_insufficient_answer(INSUFFICIENT_CONTEXT_ANSWER)
    assert not is_insufficient_answer("3 years")


def test_checked_all_pages_note() -> None:
    assert checked_all_pages_note(3) == "Searched all 3 pages"
    assert checked_all_pages_note(1) == "Searched the whole page"
    assert checked_all_pages_note(0) == "Searched the document"
    assert checked_all_pages_note(3, any_blank=True) == "Searched the document"
    assert checked_all_pages_note(1, any_blank=True) == "Searched the document"


def test_should_preload_sample_only_on_first_paint() -> None:
    assert should_preload_sample(own_pdf_mode=False, has_upload=False, is_indexed=False)
    assert not should_preload_sample(own_pdf_mode=True, has_upload=False, is_indexed=False)
    assert not should_preload_sample(own_pdf_mode=False, has_upload=True, is_indexed=False)
    assert not should_preload_sample(own_pdf_mode=False, has_upload=False, is_indexed=True)


def test_booking_cta_hides_when_blank(monkeypatch) -> None:
    monkeypatch.delenv(BOOKING_URL_ENV, raising=False)
    empty = booking_cta("")
    assert empty["href"] is None
    assert empty["prompt"] == ""
    assert empty["action"] == ""
    assert not should_show_booking("")
    assert not should_show_booking("  ")
    assert booking_url("") == ""
    assert booking_url("  ") == ""

    filled = booking_cta("https://www.upwork.com/freelancers/roxanadev")
    assert filled["href"] == "https://www.upwork.com/freelancers/roxanadev"
    assert filled["prompt"] == "Want this on your documents?"
    assert filled["action"] == "Message me on Upwork."
    assert should_show_booking("https://www.upwork.com/freelancers/roxanadev")
    monkeypatch.setenv(BOOKING_URL_ENV, "https://www.upwork.com/freelancers/roxanadev")
    assert booking_url() == "https://www.upwork.com/freelancers/roxanadev"


def test_split_answer_headline_prefers_short_first_line() -> None:
    headline, body = split_answer_headline("3 years\n\nThe term runs from the signing date.")
    assert headline == "3 years"
    assert "signing date" in body

    heading, rest = split_answer_headline("### Summary\nSpain / Madrid\nGoverning law is Spain.")
    assert heading == "Spain / Madrid"
    assert "Governing law" in rest

    only, empty = split_answer_headline(INSUFFICIENT_CONTEXT_ANSWER)
    assert only == INSUFFICIENT_CONTEXT_ANSWER
    assert empty == ""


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


def test_booking_env_is_documented() -> None:
    example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "DEMO_BOOKING_URL=https://www.upwork.com/freelancers/roxanadev" in example
    assert "cal.com" not in example.lower()
    assert "calendar" not in example.lower()


def test_starter_chips_hide_after_each_is_answered() -> None:
    assert should_show_starter_chips([])
    assert should_show_starter_chips([], chat_ready=True)
    assert should_show_starter_chips([{"role": "user", "content": "How long?"}])
    assert not should_show_starter_chips([], chat_ready=False)
    assert not should_show_starter_chips(
        [{"role": "user", "content": "How long?"}],
        chat_ready=False,
    )
    assert should_show_starter_chips(
        [
            {"role": "user", "content": "How long?"},
            {"role": "assistant", "content": "3 years"},
        ]
    )
    term = STARTER_CHIPS[0]["question"]
    assert should_show_starter_chips(
        [
            {"role": "user", "content": term},
            {"role": "assistant", "content": "3 years"},
        ]
    )
    done: list[dict[str, str]] = []
    for chip in STARTER_CHIPS:
        done.append({"role": "user", "content": chip["question"]})
        done.append({"role": "assistant", "content": "ok"})
    assert not should_show_starter_chips(done)
    assert not should_show_starter_chips([], query="How long does this agreement last?")
    assert not should_show_starter_chips(
        [{"role": "user", "content": "How long?"}],
        query="How long?",
    )


def test_sample_preload_error_offers_retry() -> None:
    copy = sample_preload_error_copy()
    assert copy["error"] == "Could not load the sample NDA."
    assert copy["retry"] == "Use sample NDA"

    from document import upload
    from document.upload import mark_sample_preload_failed, render_sample_preload_error

    class _State(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError as exc:
                raise AttributeError(name) from exc

        def __setattr__(self, name, value):
            self[name] = value

    fake = _State()
    previous = upload.st.session_state
    upload.st.session_state = fake
    try:
        mark_sample_preload_failed()
        assert fake.sample_preload_failed is True
        assert fake.doc_status == "error"
        assert "sample NDA" in fake.doc_status_detail
        assert callable(render_sample_preload_error)
    finally:
        upload.st.session_state = previous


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
    assert headline == "3 years"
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
    text = _demo_text("answer/busy_screen.py")
    assert "Working…" in text
    assert "script_ctx is not None and st.session_state.developer_mode" in text


def test_ask_path_queues_then_generates_without_write_stream() -> None:
    # Call order: form queues, retrieve and generate run, the busy screen clears the busy line.
    text = _demo_text(
        "question/form.py",
        "answer/retrieve/pipeline.py",
        "answer/retrieve/resources.py",
        "answer/retrieve/session.py",
        "answer/look_up.py",
        "answer/generate/generate_step.py",
        "answer/flow.py",
        "answer/busy_screen.py",
        "answer/cite/store_reply.py",
        "answer/cite/cards.py",
    )
    assert "queued_question" in text
    assert "st.write_stream(" not in text
    assert "AskTimeoutError" in text
    assert "run_with_timeout" in text
    assert "_collect_generated_answer" in text
    # finally still clears typing/timer so an uncaught error cannot leave them up.
    assert text.find("run_with_timeout") < text.find("typing_slot.empty()")
    assert text.find("_collect_generated_answer") < text.find("typing_slot.empty()")
    assert 'paint_status(slots.status, "answering"' in text
    assert 'id="app-ask-done"' in text
    assert "ask_paint_id" in text
    assert "Looking through the document" in CLIENT_COPY["doc_answering"]
    assert CLIENT_COPY["doc_timeout"] == ("That took too long, so I stopped. Please ask again.")


def test_followup_keeps_answering_until_cards_paint() -> None:
    """Success path must not paint ready before the post-ask rerun (busy gap)."""
    text = _demo_text("answer/cite/store_reply.py", "answer/cite/cards.py")
    success_marker = "eval_chunk_count=None if usage_blocked else len(raw_results),"
    success_at = text.find(success_marker)
    assert success_at != -1
    after_append = text[success_at : success_at + 500]
    assert "st.rerun()" in after_append
    ready_before_rerun = after_append.find('paint_status(status_slot, "ready"')
    rerun_at = after_append.find("st.rerun()")
    assert ready_before_rerun == -1 or ready_before_rerun > rerun_at
    # Idle run releases answering only after answer cards are painted.
    cards_at = text.find("with answers_slot.container()")
    release_at = text.find('doc_status") == "answering"')
    assert cards_at != -1 and release_at != -1 and cards_at < release_at


def test_upload_is_operator_only_and_copy_has_no_em_dash() -> None:
    """Visitors have no upload header unless the demo allows it. Operators do."""
    from answer.generate import upload_controls_open

    assert request_is_operator({}) is False
    assert request_is_operator({"Host": "local"}) is False
    assert request_is_operator({"X-Ops-Ok": "1"}) is True
    assert request_is_operator({"x-ops-ok": ""}) is True
    assert upload_controls_open(operator=False) is False
    assert upload_controls_open(operator=True) is True
    assert CLIENT_COPY["doc_reading"] == "Reading {name}: {step}"
    for value in CLIENT_COPY.values():
        if isinstance(value, str):
            assert "\u2014" not in value
        elif isinstance(value, tuple):
            assert "\u2014" not in "".join(value)
    panel = _demo_text(
        "answer/cite/sources_panel.py",
        "answer/cite/answer_text.py",
        "answer/cite/timing.py",
    )
    assert "\u2014" not in panel
    app = _demo_text("document/page.py")
    assert "operator = request_is_operator()" in app
    assert "upload_open = upload_controls_open(operator=operator)" in app
    assert 'key="own_pdf_toggle"' in app
    assert "if upload_open and" in app
    assert app.find("operator = request_is_operator()") < app.find('key="own_pdf_toggle"')
    assert app.find("if upload_open and") < app.find("st.file_uploader(")


def test_header_row_keeps_privacy_status_and_own_pdf() -> None:
    """The three header cells stay siblings; the data note overlays only above 40rem."""
    text = _demo_text("document/page.py")
    assert 'class="app-toolbar-mark"' in text
    assert "st.columns([1.1, 2.2, 1.4])" in text
    assert "render_privacy_badge(" in text
    assert "status_slot = status_col.empty()" in text
    assert 'key="own_pdf_toggle"' in text
    assert text.find('class="app-toolbar-mark"') < text.find("st.columns([1.1, 2.2, 1.4])")
    assert text.find("render_privacy_badge") < text.find("status_slot = status_col.empty()")
    assert text.find("status_slot = status_col.empty()") < text.find('key="own_pdf_toggle"')
    badge = (DEMO_DIR / "shared" / "page_chrome.py").read_text(encoding="utf-8")
    assert 'class="app-lock"' in badge
    assert 'class="app-lock__line"' in badge
    assert "<details" in badge
    assert '[data-testid="stHorizontalBlock"]:has(.app-lock) .app-lock' in _THEME_CSS
    assert "right: auto;" in _THEME_CSS
    assert "max-width: min(36rem, calc(100vw - 2.5rem))" in _THEME_CSS
    assert (
        '[data-testid="stHorizontalBlock"]:has(.app-lock[open]) .app-lock {\n'
        "  position: relative !important;\n"
        "}"
    ) in _THEME_CSS


def test_ask_ui_has_no_form_that_can_flash_missing_submit() -> None:
    """Streamlit 1.54 paints 'Missing Submit Button' while a form hydrates."""
    text = _demo_text(
        "app.py",
        "question/form.py",
        "answer/flow.py",
        "answer/busy_screen.py",
        "answer/cite/cards.py",
    )
    assert "st.form(" not in text
    assert "form_submit_button" not in text
    assert 'key="ask_submit"' in text
    assert "pending_question" not in text
    assert "queued_question = chip" not in text
    assert "def _on_chip_click" in text
    assert "on_click=_on_chip_click" in text
    assert "def _render_starter_chips" in text
    assert "shell_ready: bool" in text
    assert 'class="app-chips-reserve"' in text
    assert "_ASK_SHELL_EMITTED_KEY" in text
    assert "slot = st.empty()" in text
    assert "with slot.container()" in text
    assert "should_show_starter_chips(" in text
    assert "chat_ready=chat_ready" in text
    assert "shell_ready=shell_was_ready" in text
    assert "chip_slot = _render_starter_chips(" in text
    assert "slots.chips.empty()" in text
    assert "answers_slot = st.empty()" in text
    assert "def keep_earlier_answers" in text
    assert "keep_earlier_answers(slots.answers)" in text
    assert "_clear_answer_history" not in text
    assert "with answers_slot.container()" in text
    assert text.find("chip_slot = _render_starter_chips") < text.find("slots.chips.empty()")
    assert text.find("answers_slot = st.empty()") < text.find("keep_earlier_answers(slots.answers)")
    assert text.find("slots.chips.empty()") < text.find('paint_status(slots.status, "answering"')
    assert text.find("keep_earlier_answers(slots.answers)") < text.find(
        'paint_status(slots.status, "answering"'
    )
    assert text.find("keep_earlier_answers(slots.answers)") < text.find(
        "with answers_slot.container()"
    )
    assert "Press Enter to apply" not in text
    assert "on_change=_on_ask_box_commit if chat_ready else None" in text
    assert "_continue_queued_ask(queued_question)" in text
    submit_at = text.find('key="ask_submit"')
    continue_at = text.find("_continue_queued_ask(queued_question)")
    assert submit_at != -1 and continue_at != -1 and submit_at < continue_at


def test_show_page_button_label_is_in_the_sources_panel() -> None:
    text = (DEMO_DIR / "answer" / "cite" / "sources_panel.py").read_text(encoding="utf-8")
    assert "def source_chip_label" in text
    assert 'return f"Page {page} · Section {section}"' in text
    assert "click the quote" not in text.lower()
    # The toggle runs in on_click, before an ask rerun can skip the button body.
    assert "on_click=_toggle_page_preview" in text


def test_show_page_click_is_remembered_without_reaching_the_button(monkeypatch) -> None:
    """An ask rerun can skip the button. The click still opens or closes the page."""
    from answer.cite import sources_panel

    class _State(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError as exc:
                raise AttributeError(name) from exc

        def __setattr__(self, name, value):
            self[name] = value

    state = _State()

    class _St:
        session_state = state

    monkeypatch.setattr(sources_panel, "st", _St())
    preview_id = "1_0:2:Section 4 - Term"
    sources_panel._toggle_page_preview(preview_id)
    assert state.open_page_preview == preview_id
    sources_panel._toggle_page_preview(preview_id)
    assert state.open_page_preview is None


def test_enter_and_ask_queue_the_same_question_once() -> None:
    """Enter commits the box and Ask clicks. The question is queued one time.

    Also covers Enter on its own: a second commit of the same text (the echo
    rerun) does not queue again. A chip uses this same queue.

    The queue stays until the reply is stored. Popping it when the script
    starts is what dropped a look-up that the Ask click stopped mid-model.
    """
    from question.queue import (
        REPEAT_ASK_WINDOW_S,
        finish_question,
        note_started,
        queue_question,
        reply_is_stored,
        user_turn_open,
    )

    question = "How long does the agreement last?"
    state: dict = {"ask_box": question, "messages": []}
    now = 1_000.0

    # Enter / blur queues. That does not yet mean the look-up has started.
    assert queue_question(state, state["ask_box"], now=now) is True
    assert state.get("_ask_inflight", "") == ""
    # Ask, 50 ms later, text still in the box.
    assert queue_question(state, state["ask_box"], now=now + 0.05) is False
    # Enter again, still inside the window.
    assert queue_question(state, question, now=now + 0.8) is False
    assert state["queued_question"] == question
    assert state["_clear_ask_box"] is True

    # The run starts, then the Ask rerun stops it before the reply is stored.
    note_started(state, question)
    assert state["_ask_inflight"] == question
    assert reply_is_stored(state["messages"], question) is False
    assert queue_question(state, question, now=now + 30) is False
    assert state["queued_question"] == question

    # The user line is already in the transcript. Resume must not add another.
    state["messages"].append({"role": "user", "content": question})
    assert user_turn_open(state["messages"], question) is True
    assert reply_is_stored(state["messages"], question) is False

    # Reply stored. The queue is cleared here, not when the script starts.
    state["messages"].append({"role": "assistant", "content": "3 years"})
    assert reply_is_stored(state["messages"], question) is True
    finish_question(state, question, now=now + 5)
    assert state["_ask_inflight"] == ""
    assert "queued_question" not in state
    assert queue_question(state, question, now=now + 5.1) is False

    # A different question is a new look-up. A chip goes through this too.
    other = "Which law governs this agreement?"
    assert queue_question(state, other, now=now + 5.2) is True
    assert state["queued_question"] == other

    # The same text is allowed again once the window has passed and nothing is pending.
    state.pop("queued_question")
    state["_ask_inflight"] = ""
    state["_last_queued_question"] = (question, now)
    assert queue_question(state, question, now=now + REPEAT_ASK_WINDOW_S) is True

    # An older completed ask of the same text does not count as this turn's reply.
    again = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": "3 years"},
        {"role": "user", "content": question},
    ]
    assert user_turn_open(again, question) is True
    assert reply_is_stored(again, question) is False


def test_stopped_ask_is_logged_and_the_queue_is_not_popped() -> None:
    """A rerun mid-model must be visible in the log, and the question must remain queued."""
    text = _demo_text(
        "app.py",
        "question/form.py",
        "answer/flow.py",
        "answer/attempt.py",
        "answer/generate/generate_step.py",
    )
    assert 'pop("queued_question"' not in text
    assert "pop('queued_question'" not in text
    assert "pop(QUEUED_QUESTION" not in text
    assert 'log_ask_stage("interrupted"' in text
    assert 'log_ask_stage("abandoned"' in text
    assert "anthropic_call_start" in text
    assert "anthropic_call_end" in text
    assert "anthropic_timeout" in text
    assert "RerunException" in text
    assert "StopException" in text


def test_ask_button_queues_through_the_same_callback_as_enter() -> None:
    text = _demo_text("question/form.py")
    assert "def _on_ask_click" in text
    assert "on_click=_on_ask_click if chat_ready else None" in text
    assert "if submitted and _queue_question" not in text
    assert "return queue_question(st.session_state, text)" in text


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


def test_sample_nda_copy_matches_pdf() -> None:
    from ai_doc.rag.pdfium import read_page_texts

    pages = read_page_texts(SAMPLE_NDA)
    assert len(pages) == 3
    assert "Section 4 - Term" in pages[1]
    assert SECTION_4_SENTENCE in " ".join(pages[1].split())
    assert "Section 7 - Governing Law" in pages[2]
    assert GOVERNING_LAW_QUOTE in " ".join(pages[2].split())


PAGE_BG = (247, 247, 245)  # --app-bg / --app-paper
BEIGE_BG = (251, 246, 238)  # --app-warn-bg
INK = (26, 31, 36)  # --app-ink
BROWN = (107, 83, 48)  # --app-warn
SCREENSHOTS = PROJECT_ROOT / "docs" / "screenshots"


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


def test_visitor_header_is_a_quiet_portfolio_link() -> None:
    """Invite visitors get Back to portfolio. Operators still get Log out."""
    header = (PROJECT_ROOT / "deploy" / "brand_header.html").read_text(encoding="utf-8")
    css = (PROJECT_ROOT / "vendor" / "demo-kit" / "demo-kit.css").read_text(encoding="utf-8")
    theme = (PROJECT_ROOT / "vendor" / "demo-kit" / "theme.js").read_text(encoding="utf-8")
    start = header.find('id="demo-exit"')
    assert start != -1
    open_at = header.rfind("<a", 0, start)
    tag = header[open_at : header.find(">", start) + 1]
    assert 'href="https://roxanatapia.dev/"' in tag
    assert "target=" not in tag
    assert "btn-primary" not in tag
    assert "Back to portfolio" in header
    assert "Log out" in header
    assert "Exit demo" not in header
    assert "/invite/exit" not in header
    assert ".dk-exit-ops" in css and "display: none" in css
    assert 'html[data-operator="true"] .dk-exit' in css
    assert 'link.setAttribute("href", "/ops/logout")' in theme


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
