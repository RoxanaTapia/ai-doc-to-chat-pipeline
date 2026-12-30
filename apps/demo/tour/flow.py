"""The five steps, in order. Only the current step's content is on screen."""

from __future__ import annotations

import streamlit as st

from document.page import render_document
from setup.dev_switches import open_your_turn_for_stub
from setup.session_keys import BENEFITS_PLAYED
from setup.settings import DemoSettings
from tour.answer import seed_capture_storyboard
from tour.chrome.page_chrome import inject_demo_styles, request_is_operator
from tour.screens.ask import render_ask_step
from tour.screens.done import render_done_step
from tour.screens.story import render_story_step
from tour.screens.try_unanswerable import render_try_step
from tour.screens.your_turn import render_your_turn
from tour.steps.markers import mark_step_painted, mark_tour_step
from tour.steps.state import ASK, DONE, STORY, TRY, YOURS, current_step
from tour.steps.stepper import render_stepper


def render_guided_demo(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """One step at a time, ending with the tool left open.

    Story: the stepper is the tour. A click moves it, and a finished step can be reopened.
    Steps: setup, the stepper, the current screen, then the painted mark.
    Downstream: each screen file paints only its own content.
    """
    # Step 1: stub switches, styles, and the storyboard, in the order the page needs.
    _setup_tour(show_sidebar=show_sidebar)
    # Step 2: the five labels.
    render_stepper()
    step = current_step()
    mark_tour_step(step)
    # Step 3: only the current screen.
    _SCREENS[step](settings=settings, show_sidebar=show_sidebar)
    # Step 4: after the cards, so a step change can wait until they have painted.
    mark_step_painted(step)


def _setup_tour(*, show_sidebar: bool) -> None:
    """Dev switches, styles, and the storyboard, in the order the page needs.

    Story: a capture or a stub can open a later step before anything paints.
    Steps: the stub switch, the benefits reset, the styles, then the storyboard.
    Downstream: the stepper and the current screen paint after this.
    """
    # Step 1: a stub run may open Your turn.
    open_your_turn_for_stub()
    # Step 2: the close fade plays again unless this visit is already on Done.
    _reset_close_fade()
    # Step 3: the page styles.
    inject_demo_styles(hide_sidebar=not show_sidebar)
    # Step 4: stills can paint canned answers.
    seed_capture_storyboard()


def _reset_close_fade() -> None:
    """The close fade plays again unless this visit is already on Done."""
    if current_step() != DONE:
        st.session_state.pop(BENEFITS_PLAYED, None)


def _paint_story(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """The story. The document opens only for an operator.

    Story: a visitor sees the scene. An operator can also open the document.
    Steps: open the document when this visit may see it, then paint the story.
    Downstream: Start the tour opens Ask.
    """
    # Step 1: an operator can open the document on the story.
    _open_story_document(settings=settings, show_sidebar=show_sidebar)
    # Step 2: the scene and the guide.
    render_story_step()


def _open_story_document(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """The document on the story, only for a developer or an operator."""
    if show_sidebar or request_is_operator():
        render_document(settings=settings, show_sidebar=show_sidebar)


_SCREENS = {
    STORY: _paint_story,
    ASK: render_ask_step,
    TRY: render_try_step,
    YOURS: render_your_turn,
    DONE: render_done_step,
}
