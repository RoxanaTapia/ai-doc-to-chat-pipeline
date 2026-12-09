"""The header stays intact from the first paint through an answer."""

from __future__ import annotations

import session_page as page
from session_page import (
    ASK_KEY,
    DEMO_DIR,
    TERM_CHIP_KEY,
)


def test_header_stays_intact_through_load_ask_and_answer(stub_env) -> None:
    """Privacy badge and status stay on the page from load through answer.

    Visitors do not get Try your own PDF. The data note lives in the lock
    details; CSS overlays it so this row cannot wrap the status under the note.
    """
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.session_state["sample_preload_failed"] = True
    at.run(timeout=30)
    assert not at.exception
    assert not page.chip_button_keys(at)
    assert page.has_button(at, "step_next_story")

    at.session_state["sample_preload_failed"] = False
    at.run(timeout=30)
    assert not at.exception
    assert page.session_get(at, "vector_store") is not None
    page.open_questions(at)
    assert TERM_CHIP_KEY in page.chip_button_keys(at)
    assert "Your document stays private." in page.markdown_blob(at)
    assert "Only the passages needed go to the AI, never the whole file." in page.markdown_blob(at)

    at.button(TERM_CHIP_KEY).click()
    at.run(timeout=30)
    assert not at.exception
    assert "app-doc-flat" in page.markdown_blob(at)
    assert TERM_CHIP_KEY in page.chip_button_keys(at)
    assert len(page.chip_button_keys(at)) == 3
    messages = page.session_get(at, "messages") or []
    assistants = [m for m in messages if m.get("role") == "assistant"]
    assert assistants and "Spain." in (assistants[0].get("content") or "")
    assert "Which law applies?" in page.card_questions(at)
    assert "Missing Submit Button" not in " ".join(
        str(getattr(err, "value", err)) for err in at.error
    )


def test_client_first_load_has_no_missing_submit_button(stub_env) -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception
    error_text = " ".join(str(getattr(err, "value", err)) for err in at.error)
    assert "Missing Submit Button" not in error_text
    assert "missing submit" not in error_text.lower()
    assert page.session_get(at, "vector_store") is not None
    assert page.has_button(at, "step_next_story")
    assert not page.has_button(at, ASK_KEY)
