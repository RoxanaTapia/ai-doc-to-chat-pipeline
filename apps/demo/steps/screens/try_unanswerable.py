"""Step 3: a question the sample does not answer."""

from __future__ import annotations

from setup.settings import DemoSettings
from shared.page_copy import STARTER_CHIPS
from steps.chat.chat import ScriptedQuestion, render_scripted_chat
from steps.tour.markers import mark_later_step
from steps.tour.state import TRY

TRY_QUESTION = ScriptedQuestion(
    question=STARTER_CHIPS[2]["question"],
    intro="Ask something not in the document.",
    tip=None,
    field_key="try_box_script",
    highlight="clear",
)


def render_try_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """Suggest the off-topic question, then show only that reply.

    Story: a penalty fee is not in the sample, and no page is marked.
    Steps: mark the later step, then paint the scripted chat.
    Downstream: Your turn opens with a fresh page.
    """
    # Step 1: the later-step mark.
    mark_later_step()
    # Step 2: the one prepared question.
    render_scripted_chat(
        TRY_QUESTION,
        step=TRY,
        settings=settings,
        show_sidebar=show_sidebar,
    )
