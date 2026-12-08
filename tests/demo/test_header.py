"""The header stays intact from the first paint through an answer."""

from __future__ import annotations

import session_page as page
from session_page import (
    ASK_KEY,
    DEMO_DIR,
    TERM_CHIP_KEY,
    TERM_QUESTION,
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
    page.assert_header_intact(at)
    assert not page.chip_button_keys(at)

    at.session_state["sample_preload_failed"] = False
    at.run(timeout=30)
    assert not at.exception
    assert page.session_get(at, "vector_store") is not None
    page.assert_header_intact(at)
    assert TERM_CHIP_KEY in page.chip_button_keys(at)
    blob = page.markdown_blob(at)
    assert "privacy_open" in {str(getattr(btn, "key", "") or "") for btn in at.button}
    assert "app-doc-flat" in blob

    at.button(TERM_CHIP_KEY).click()
    at.run(timeout=30)
    assert not at.exception
    page.assert_header_intact(at)
    assert TERM_CHIP_KEY not in page.chip_button_keys(at)
    assert len(page.chip_button_keys(at)) == 1
    messages = page.session_get(at, "messages") or []
    assistants = [m for m in messages if m.get("role") == "assistant"]
    assert assistants and "Three years." in (assistants[0].get("content") or "")
    assert TERM_QUESTION in page.card_questions(at)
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
    assert at.button(ASK_KEY) is not None
