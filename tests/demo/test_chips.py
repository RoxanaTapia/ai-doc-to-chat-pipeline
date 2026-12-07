"""Starter chips cite a page, and a missing fee is refused."""

from __future__ import annotations

import session_page as page
from session_page import (
    ASK_KEY,
    DEMO_DIR,
    FEE_QUESTION,
    LAW_QUESTION,
    STARTER_CHIPS,
    TERM_CHIP_KEY,
    TERM_QUESTION,
)

from shared.page_copy import BOOKING_PAGE_URL


def test_chips_cite_the_page_and_refuse_when_the_fee_is_missing(stub_env) -> None:
    # Given the sample NDA is loaded and the three starter chips are showing.
    # When each chip is tapped.
    # Then the term and the law cite a page, and the penalty fee is an honest miss.
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception
    labels = [str(getattr(btn, "label", "") or "") for btn in at.button]
    own = {str(getattr(btn, "key", "") or "") for btn in at.button}
    assert "own_pdf_toggle" not in own
    assert "Try your own PDF" not in " ".join(labels)

    for chip in STARTER_CHIPS:
        at.button(f"chip_{chip['label']}").click()
        at.run(timeout=30)
        assert not at.exception

    labels = [str(getattr(btn, "label", "") or "") for btn in at.button]
    blob = page.markdown_blob(at)
    assert any(label.startswith("Page 2 · Section") for label in labels)
    assert any(label.startswith("Page 3 · Section") for label in labels)
    assert "Searched all 3 pages" in blob
    assert "Sample walkthrough" in blob
    assert "3 questions · 3 sources · 1 honest no" in blob
    assert "Book a call" in blob
    assert "Back to portfolio" in blob
    assert "https://roxanatapia.dev/" in blob
    end = blob.split('<section class="app-end">', 1)[1].split("</section>", 1)[0]
    book = page.anchor_open(end, "Book a call")
    back = page.anchor_open(end, "Back to portfolio")
    assert f'href="{BOOKING_PAGE_URL}"' in book
    assert 'target="_blank"' in book
    assert "roxanatapia.dev" not in book
    assert 'href="https://roxanatapia.dev/"' in back
    assert "target=" not in back
    footer = blob.split("<footer", 1)[1].split("</footer>", 1)[0]
    footer_book = page.anchor_open(footer, "Book a call")
    assert f'href="{BOOKING_PAGE_URL}"' in footer_book
    assert "roxanatapia.dev" not in footer_book
    assert "Exit demo" not in blob
    assert "/invite/exit" not in blob
    assert "sample-nda.pdf" not in blob
    assert blob.count("data-ask-timing") >= 3


def test_starter_chips_hidden_until_chat_ready(stub_env) -> None:
    """No chips before the document is indexed; they appear once chat is ready."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.session_state["sample_preload_failed"] = True
    at.run(timeout=30)
    assert not at.exception
    assert page.session_get(at, "vector_store") is None
    assert not page.chip_button_keys(at)
    assert not page.chip_label_visible(at)
    assert at.button(ASK_KEY).disabled

    at.session_state["sample_preload_failed"] = False
    at.run(timeout=30)
    assert not at.exception
    assert page.session_get(at, "vector_store") is not None
    assert TERM_CHIP_KEY in page.chip_button_keys(at)
    assert len(page.chip_button_keys(at)) == 3
    assert page.chip_label_visible(at)
    assert not at.button(ASK_KEY).disabled

    at.button(TERM_CHIP_KEY).click()
    at.run(timeout=30)
    assert not at.exception
    messages = page.session_get(at, "messages") or []
    users = [m for m in messages if m.get("role") == "user"]
    assistants = [m for m in messages if m.get("role") == "assistant"]
    assert users and users[0]["content"] == TERM_QUESTION
    assert assistants and "Three years." in (assistants[0].get("content") or "")
    assert TERM_CHIP_KEY not in page.chip_button_keys(at)
    assert len(page.chip_button_keys(at)) == 2
    assert page.chip_label_visible(at)


def test_starter_chip_submits_and_answers(stub_env) -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception
    assert page.session_get(at, "vector_store") is not None
    assert TERM_CHIP_KEY in page.chip_button_keys(at)

    at.button(TERM_CHIP_KEY).click()
    at.run(timeout=30)
    assert not at.exception

    messages = page.session_get(at, "messages") or []
    users = [m for m in messages if m.get("role") == "user"]
    assistants = [m for m in messages if m.get("role") == "assistant"]
    assert users and users[0]["content"] == TERM_QUESTION
    assert assistants and "Three years." in (assistants[0].get("content") or "")
    ask_box = page.session_get(at, "ask_box", "")
    assert ask_box in {"", None}
    assert TERM_CHIP_KEY not in page.chip_button_keys(at)
    assert len(page.chip_button_keys(at)) == 2
    leaked = "\n".join(page.plain_markdown_values(at))
    assert LAW_QUESTION not in leaked
    assert FEE_QUESTION not in leaked
    assert TERM_QUESTION in page.card_questions(at)
