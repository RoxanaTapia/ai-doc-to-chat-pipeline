"""Step 2: one question. Send shows the answer and the cited page."""

from __future__ import annotations

from dataclasses import dataclass

from setup.settings import DemoSettings
from shared.page_copy import STARTER_CHIPS
from steps.chat.chat import render_scripted_chat
from steps.tour.markers import mark_later_step
from steps.tour.state import ASK


@dataclass(frozen=True)
class _AskScreen:
    """The one prepared question on Ask, and the copy around it."""

    question: str
    intro: str
    tip: str
    field_key: str


_ASK = _AskScreen(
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
    _paint_ask_chat(settings=settings, show_sidebar=show_sidebar)


def _paint_ask_chat(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """The scripted chat for the term question."""
    render_scripted_chat(
        settings=settings,
        show_sidebar=show_sidebar,
        step=ASK,
        question=_ASK.question,
        intro=_ASK.intro,
        tip=_ASK.tip,
        field_key=_ASK.field_key,
    )
