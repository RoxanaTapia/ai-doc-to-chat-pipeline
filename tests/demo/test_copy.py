"""Visitor copy, the footer, and the privacy line."""

from __future__ import annotations

import logging

from demo_text import demo_text
from paths import repo_root

from ai_doc.rag.answer.checks import INSUFFICIENT_CONTEXT_ANSWER, is_insufficient_answer
from ask.generate import anthropic_user_reason
from tour.copy.pick_sentence import (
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
from tour.copy.sentences import BOOKING_URL_ENV, CLIENT_COPY, STARTER_CHIPS
from tour.page.footer import client_footer_html, request_is_operator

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
_CASE_PAGE = "https://roxanatapia.dev/cases/pdf-chat"
_BOOKING_PAGE = (
    "https://calendar.google.com/calendar/appointments/schedules/"
    "AcZssZ3r5LJ7bPLsMMNRH2fcH9DkzDNTf8oA8XIg0NX9aNpoKezPGMN2Z2OTD-baqG9XoB5vfehzJnzt?gv=true"
)


def test_hero_is_one_subtitle() -> None:
    assert CLIENT_COPY["hero_kicker"] == "Imagine you run a small agency in Berlin."
    assert CLIENT_COPY["hero_title"] == (
        "A new partner sends you a confidentiality agreement (an NDA) to sign by Friday."
    )
    assert CLIENT_COPY["hero_lead"] == (
        "Get the answers you care about in seconds, with the page that proves each one."
    )
    assert "\u2014" not in CLIENT_COPY["hero_kicker"]
    assert "\u2014" not in CLIENT_COPY["hero_title"]
    assert "\u2014" not in CLIENT_COPY["hero_lead"]
    assert "100%" not in CLIENT_COPY["hero_title"]
    assert "TTL" not in CLIENT_COPY["hero_lead"]
    assert "simulation" not in CLIENT_COPY["hero_lead"].lower()


def _footer_anchor(markup: str, label: str) -> str:
    """The opening tag of the footer link whose text is ``label``."""
    start = markup.find(f">{label}</a>")
    assert start != -1, label
    open_at = markup.rfind("<a", 0, start)
    assert open_at != -1, label
    return markup[open_at:start]


def test_client_footer_is_the_kit_footer() -> None:
    html = client_footer_html()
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
    assert "app-how__line" not in html
    assert "Claude" not in html
    assert "Exit demo" not in html
    assert "fonts.googleapis.com" not in html
    from tour.style import _THEME_CSS

    theme = _THEME_CSS
    assert "footer.dk-footer" in theme
    assert "visibility: visible !important" in theme
    assert "text-decoration: none !important" in theme
    assert "dk-footer-care" in html
    assert "--type-small" in theme
    assert "--app-card-shadow" in theme
    app = (DEMO_DIR / "app.py").read_text(encoding="utf-8")
    assert "page_icon=str(_FAVICON)" in app
    assert 'static" / "brand" / "favicon.png"' in app


def _hosted_privacy(vendor: str) -> str:
    return (
        "This chat stays in this browser session. "
        "Only the passages used for an answer go to "
        f"{vendor}. "
        "The question text is kept for two days, then dropped. "
        "A short preview is written to the server log while an answer is prepared."
    )


def test_privacy_wording_matches_session_lifetime() -> None:
    """Pin the visitor lines so they cannot claim a delete the code does not do."""
    anthropic = privacy_line_for_provider("anthropic")
    openai = privacy_line_for_provider("openai")
    xai = privacy_line_for_provider("xai")
    dummy = privacy_line_for_provider("dummy")
    assert anthropic == _hosted_privacy("Claude")
    assert openai == _hosted_privacy("OpenAI")
    assert xai == _hosted_privacy("Grok")
    assert dummy == (
        "This chat stays in this browser session. "
        "Answers are prepared on this server. "
        "The question text is kept for two days, then dropped. "
        "A short preview is written to the server log while an answer is prepared."
    )
    for line in (anthropic, openai, xai, dummy):
        assert "your data" not in line.lower()
    for line in (anthropic, openai, xai, dummy):
        assert "deleted" not in line.lower()
        assert "dsgvo" not in line.lower()
        assert "gdpr" not in line.lower()
    assert "never leave" not in anthropic
    assert "OpenAI" not in anthropic
    assert "Claude" not in openai
    assert "passages" not in dummy


def test_anthropic_badge_never_says_private_local_or_offline() -> None:
    label = privacy_badge_for_provider("anthropic")
    assert label == "Privacy"
    lowered = label.lower()
    assert "private" not in lowered
    assert "local" not in lowered
    assert "offline" not in lowered
    assert privacy_badge_for_provider("dummy") == label
    assert privacy_badge_for_provider("openai") == label
    assert privacy_badge_for_provider("xai") == label


def test_model_menu_keeps_claude_and_greys_the_others() -> None:
    """Claude is selected. OpenAI and Grok are disabled and do not switch models."""
    from tour.copy.pick_sentence import hosted_model_menu, progress_marks
    from tour.page.footer import model_menu_html

    menu = hosted_model_menu("anthropic")
    assert menu["current"] == "Claude"
    assert menu["others"] == ["OpenAI", "Grok"]
    html = model_menu_html("anthropic")
    assert "<option selected>Claude</option>" in html
    assert "<option disabled>OpenAI · for your project</option>" in html
    assert "<option disabled>Grok · for your project</option>" in html
    assert "<a " not in html
    assert progress_marks(None, page_checked=False)[0] == "current"
    asked = [
        {"role": "user", "content": "How long does this last?"},
        {"role": "assistant", "content": "Three years."},
    ]
    assert progress_marks(asked, page_checked=False)[1] == "done"


def test_earlier_turn_label_is_question_and_page() -> None:
    from tour.answer_card.cards import collapsed_turn_label

    label = collapsed_turn_label(
        "How long does this last?",
        [{"page": 2, "section": "4", "preview": "Section 4 - Term stays three years."}],
        "Three years.",
    )
    assert label.startswith("How long does this last?")
    assert "Page 2" in label
    bare = collapsed_turn_label("What's the penalty fee?", [], "Not in the document.")
    assert bare == "What's the penalty fee?"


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
    with caplog.at_level(logging.WARNING, logger="ask.generate.errors"):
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
    assert should_show_starter_chips(done)
    assert not should_show_starter_chips([], query="How long does this agreement last?")
    assert not should_show_starter_chips(
        [{"role": "user", "content": "How long?"}],
        query="How long?",
    )


def test_sample_preload_error_offers_retry() -> None:
    copy = sample_preload_error_copy()
    assert copy["error"] == "Could not load the sample NDA."
    assert copy["retry"] == "Use sample NDA"

    from document import load_sample
    from document.load_sample import mark_sample_preload_failed, render_sample_preload_error

    class _State(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError as exc:
                raise AttributeError(name) from exc

        def __setattr__(self, name, value):
            self[name] = value

    fake = _State()
    previous = load_sample.st.session_state
    load_sample.st.session_state = fake
    try:
        mark_sample_preload_failed()
        assert fake.sample_preload_failed is True
        assert fake.doc_status == "error"
        assert "sample NDA" in fake.doc_status_detail
        assert callable(render_sample_preload_error)
    finally:
        load_sample.st.session_state = previous


def test_upload_is_operator_only_and_copy_has_no_em_dash() -> None:
    """Visitors have no upload header unless the demo allows it. Operators do."""
    from document.upload_limits import upload_controls_open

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
    panel = demo_text(
        "tour/answer_card/cards.py",
        "tour/answer_card/answer_text.py",
        "tour/answer_card/timing.py",
    )
    assert "\u2014" not in panel
    app = demo_text("document/prepare.py", "document/take_upload.py")
    assert "operator = request_is_operator()" in app
    assert "upload_open = upload_controls_open(operator=operator)" in app
    assert 'key="own_pdf_toggle"' in app
    assert "if upload_open and" in app
    assert app.find("operator = request_is_operator()") < app.find('key="own_pdf_toggle"')
    assert app.find("if upload_open and") < app.find("st.file_uploader(")


def test_header_row_keeps_status_and_own_pdf() -> None:
    """The document card is not a button. Privacy opens from the footer."""
    text = demo_text("document/prepare.py", "document/take_upload.py")
    status = demo_text("document/status.py")
    viewer = demo_text("tour/pdf_view/viewer.py")
    assert 'class="app-toolbar-mark"' in text
    assert "st.columns([4.2, 1.2])" in text
    assert "render_privacy_badge(" not in text
    assert "sample_doc_chip" not in status
    assert "app-doc-flat" in viewer
    assert 'key="own_pdf_toggle"' in text
    badge = (DEMO_DIR / "tour" / "page" / "footer.py").read_text(encoding="utf-8")
    assert "@st.dialog" in badge
    assert 'key="privacy_open"' in badge
    assert "<details" not in badge
    assert "st.dialog" in badge or "@st.dialog" in badge


def test_visitor_header_is_a_quiet_portfolio_link() -> None:
    """Visitors get Back to portfolio. Operators still get Log out."""
    header = (PROJECT_ROOT / "deploy" / "first_paint" / "brand_header.html").read_text(
        encoding="utf-8"
    )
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
