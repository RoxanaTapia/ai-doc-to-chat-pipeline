"""Step 3: a question the sample does not answer."""

from __future__ import annotations

from dataclasses import dataclass

from setup.settings import DemoSettings
from shared.page_copy import STARTER_CHIPS
from steps.chat.chat import render_scripted_chat
from steps.tour.markers import mark_later_step
from steps.tour.state import TRY


@dataclass(frozen=True)
class _TryScreen:
    """The off-topic question on this step, and the copy around it."""

    question: str
    intro: str
    field_key: str
    highlight: str


_TRY = _TryScreen(
    question=STARTER_CHIPS[2]["question"],
    intro="Ask something not in the document.",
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
    _paint_try_chat(settings=settings, show_sidebar=show_sidebar)


def _paint_try_chat(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """The scripted chat for the question the sample does not answer."""
    render_scripted_chat(
        settings=settings,
        show_sidebar=show_sidebar,
        step=TRY,
        question=_TRY.question,
        intro=_TRY.intro,
        tip=None,
        field_key=_TRY.field_key,
        highlight=_TRY.highlight,
    )
