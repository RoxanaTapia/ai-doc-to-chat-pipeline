"""The tour moves one step at a time, and an answer is what unlocks Next."""

from __future__ import annotations

import session_page as page
from session_page import DEMO_DIR


def test_next_and_finish_wait_for_an_answer(stub_env) -> None:
    """Next and finish wait for an answer."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(DEMO_DIR / "app.py"), default_timeout=30)
    at.run(timeout=30)
    assert not at.exception
    assert (page.session_get(at, "demo_step") or 1) == 1
    assert "by Friday." in page.markdown_blob(at)

    at.button("step_next_story").click()
    at.run(timeout=30)
    assert at.button("step_next_ask").disabled is True

    at.button(page.SCRIPTED_SEND_KEY).click()
    at.run(timeout=30)
    assert at.button("step_next_ask").disabled is False
    assert "Three years." in page.markdown_blob(at)

    at.button("step_next_ask").click()
    at.run(timeout=30)
    assert at.button("step_next_try").disabled is True
    at.button("FormSubmitter:chat_form_try_box_script-Send").click()
    at.run(timeout=30)
    assert at.button("step_next_try").disabled is False
    assert "cover that" in page.markdown_blob(at)

    at.button("step_next_try").click()
    at.run(timeout=30)
    assert page.session_get(at, "demo_step") == 4
    assert at.button("step_finish").disabled is True

    page.ask(at, "Which law applies?")
    assert at.button("step_finish").disabled is False
    assert "Spain" in page.markdown_blob(at)

    at.button("step_finish").click()
    at.run(timeout=30)
    blob = page.markdown_blob(at)
    assert 'class="app-close' in blob
    assert "data-close-form" in blob
    assert "Your name" in blob
    assert "you@company.com" in blob

    at.button("tour_restart_btn").click()
    at.run(timeout=30)
    assert page.session_get(at, "demo_step") == 1
    assert "by Friday." in page.markdown_blob(at)


def test_a_long_answer_keeps_a_lead_and_offers_show_more() -> None:
    """A long answer keeps a lead and offers show more."""
    from tour.chat.bubble import _body_html

    rest = "The remainder stays in the bubble. " * 12
    drawn = _body_html(f"Three years. {rest}")
    assert 'class="app-answer-bubble__lead"' in drawn
    assert "Three years." in drawn
    assert "Show more" in drawn
    assert "app-answer-bubble__rest--clamp" in drawn
