"""The first screen is one step at a time."""

from __future__ import annotations

import session_page as page
from session_page import DEMO_DIR, TERM_CHIP_KEY


def test_story_is_the_only_step_until_the_visitor_clicks(stub_env) -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception
    assert page.has_button(at, "step_next_story")
    assert not page.chip_button_keys(at)
    assert not page.has_button(at, "ask_submit")
    titles = " ".join(getattr(block, "value", "") or "" for block in at.title)
    assert "by Friday." in titles
    blob = page.markdown_blob(at)
    assert 'class="app-guide"' in blob
    assert "This is the sample NDA" not in blob
    assert "<footer" in blob
    end = blob.split("<footer", 1)[1]
    assert "Built by Roxana Tapia" in end
    assert "How it's built" in end
    assert "Book a call" in end
    assert "Back to portfolio" not in end

    at.button("step_next_story").click()
    at.run(timeout=30)
    assert page.has_button(at, "script_ask_term")
    assert not page.chip_button_keys(at)
    assert not page.has_button(at, "ask_submit")

    at.button("script_ask_term").click()
    at.run(timeout=30)
    assert page.session_get(at, "demo_step") == 3
    assert "app-doc-flat" in page.markdown_blob(at)
    assert page.has_button(at, "step_next_check")

    page.open_questions(at)
    assert TERM_CHIP_KEY in page.chip_button_keys(at)
    assert page.has_button(at, "ask_submit")
    assert "Your turn" in " ".join(getattr(block, "value", "") or "" for block in at.title)
