"""Step 3: a question the sample does not answer."""

from __future__ import annotations

from setup.settings import DemoSettings
from tour.chat.chat import render_scripted_chat
from tour.chat.highlight import Highlight
from tour.chat.pane_spec import ScriptedQuestion
from tour.copy.sentences import STARTER_CHIPS
from tour.page.markers import mark_later_step
from tour.page.state import TRY

TRY_QUESTION = ScriptedQuestion(
    question=STARTER_CHIPS[2]["question"],
    empty_text="Ask something not in the document.",
    tip=None,
    input_key="try_box_script",
    highlight=Highlight.CLEAR,
)


def render_try_step(*, settings: DemoSettings) -> None:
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
    )
