"""Step 2: one question. Send shows the answer and the cited page."""

from __future__ import annotations

from setup.settings import DemoSettings
from tour.chat.chat import ScriptedQuestion, render_scripted_chat
from tour.copy.page_copy import STARTER_CHIPS
from tour.steps.markers import mark_later_step
from tour.steps.state import ASK

ASK_QUESTION = ScriptedQuestion(
    question=STARTER_CHIPS[0]["question"],
    intro="Ask something the document answers.",
    tip="Tip: click the page reference anytime to jump back to the source.",
    field_key="ask_box_script",
)


def render_ask_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """One question, already in the box. Send reveals the page.

    Story: the visitor asks how long the agreement lasts.
    Steps: mark the later step, then paint the scripted chat.
    Downstream: Next opens the question the sample does not answer.
    """
    # Step 1: the later-step mark.
    mark_later_step()
    # Step 2: the one prepared question.
    render_scripted_chat(
        ASK_QUESTION,
        step=ASK,
        settings=settings,
        show_sidebar=show_sidebar,
    )
