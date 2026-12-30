"""Starter chips cite a page, and a missing fee is refused."""

from __future__ import annotations

import session_page as page
from session_page import (
    ASK_KEY,
    DEMO_DIR,
    FEE_QUESTION,
)

from tour.copy.page_copy import BOOKING_PAGE_URL, YOUR_TURN_CHIPS


def test_chips_cite_the_page_and_refuse_when_the_fee_is_missing(stub_env) -> None:
    """Chips cite the page and refuse when the fee is missing."""
    # Given the sample NDA is loaded and the three starter chips are showing.
    # When each chip is tapped.
    # Then the term and the law cite a page, and the penalty fee is an honest miss.
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception
    page.open_questions(at)
    labels = [str(getattr(btn, "label", "") or "") for btn in at.button]
    own = {str(getattr(btn, "key", "") or "") for btn in at.button}
    assert "own_pdf_toggle" not in own
    assert "Try your own PDF" not in " ".join(labels)

    for chip in YOUR_TURN_CHIPS:
        page.ask(at, chip["question"])
        assert not at.exception

    labels = [str(getattr(btn, "label", "") or "") for btn in at.button]
    blob = page.markdown_blob(at)
    messages = page.session_get(at, "messages") or []
    assistants = [m for m in messages if m.get("role") == "assistant"]
    assert len(assistants) == 3
    assert any(m.get("sources") for m in assistants)
    assert "Who may see the information?" in page.card_questions(at)
    page.ask(at, FEE_QUESTION)
    blob = page.markdown_blob(at)
    labels = [str(getattr(btn, "label", "") or "") for btn in at.button]
    assert "Searched all 3 pages" in blob
    assert "Sample walkthrough" not in blob
    visible = " ".join(labels) + "\n" + blob
    assert "The story" in visible
    assert "Your turn" in visible
    assert "Book a call" in blob
    assert "https://roxanatapia.dev/" in blob
    assert blob.count("<footer") == 1
    end = blob.split("<footer", 1)[1].split("</footer>", 1)[0]
    book = page.anchor_open(end, "Book a call")
    assert "Back to portfolio" not in end
    assert "Privacy" not in end
    assert f'href="{BOOKING_PAGE_URL}"' in book
    assert 'target="_blank"' in book
    assert "roxanatapia.dev" not in book
    assert "Built by Roxana Tapia" in blob
    assert "How it's built" in end
    assert "Exit demo" not in blob
    assert "/invite/exit" not in blob
    assert "sample-nda.pdf" not in blob
    assert "app-page-badge" in blob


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
    assert not page.has_button(at, ASK_KEY)

    at.session_state["sample_preload_failed"] = False
    at.run(timeout=30)
    page.open_questions(at)
    assert not at.exception
    assert page.session_get(at, "vector_store") is not None
    assert page.suggestions_visible(at)
    assert not at.button(page.SEND_KEY).disabled

    page.ask(at, "Which law applies?")
    assert not at.exception
    messages = page.session_get(at, "messages") or []
    users = [m for m in messages if m.get("role") == "user"]
    assistants = [m for m in messages if m.get("role") == "assistant"]
    assert users and users[0]["content"] == "Which law applies?"
    assert assistants and "Spain." in (assistants[0].get("content") or "")
    assert page.suggestions_visible(at)


def test_starter_chip_submits_and_answers(stub_env) -> None:
    """Starter chip submits and answers."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception
    page.open_questions(at)
    assert page.session_get(at, "vector_store") is not None
    assert page.suggestions_visible(at)

    page.ask(at, "Which law applies?")
    assert not at.exception

    messages = page.session_get(at, "messages") or []
    users = [m for m in messages if m.get("role") == "user"]
    assistants = [m for m in messages if m.get("role") == "assistant"]
    assert users and users[0]["content"] == "Which law applies?"
    assert assistants and "Spain." in (assistants[0].get("content") or "")
    assert page.suggestions_visible(at)
    leaked = "\n".join(page.plain_markdown_values(at))
    assert "What counts as confidential?" not in leaked
    assert FEE_QUESTION not in leaked
    assert "Which law applies?" in page.card_questions(at)
