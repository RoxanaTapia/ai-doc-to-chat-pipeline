"""Step 2: one question. Send shows the answer and the cited page."""

from __future__ import annotations

from setup.settings import DemoSettings
from shared.page_copy import STARTER_CHIPS
from steps.chat.chat import render_scripted_chat
from steps.tour.markers import mark_later_step
from steps.tour.state import ASK

_INTRO = "Ask something the document answers."
_TIP = "Tip: click the page reference anytime to jump back to the source."


def render_ask_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """One question, already in the box. Send reveals the page.

    Story: the visitor asks how long the agreement lasts.
    Steps: the intro, the chat, then the highlighted page.
    Downstream: Next opens the question the sample does not answer.
    """
    question = STARTER_CHIPS[0]["question"]
    mark_later_step()
    render_scripted_chat(
        settings=settings,
        show_sidebar=show_sidebar,
        step=ASK,
        question=question,
        intro=_INTRO,
        tip=_TIP,
        field_key="ask_box_script",
    )
