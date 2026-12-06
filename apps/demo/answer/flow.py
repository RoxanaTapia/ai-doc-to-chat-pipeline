"""Phase D, answer: the stages in order, from the queued question to the stored reply.

Retrieve, context guard, usage cap, generate, then store and rerun. Each step
takes its inputs as arguments and returns a frozen result. Session writes stay
where the old inline path made them: a write is a yield point for a pending
Ask rerun, so its place relative to the stash and the logs matters.
"""

from __future__ import annotations

from answer.attempt import log_if_rerun_stops, start_or_resume_attempt
from answer.busy_screen import (
    answer_area,
    run_busy,
    show_page_as_answering,
    show_question_with_typing_dots,
)
from answer.cite import save_answer_and_repaint
from answer.dev_panels import show_developer_panels
from answer.look_up import look_up
from document.status import chat_blocked_user_message, paint_status
from setup.settings import DemoSettings
from shared.models import PageSlots

EMPTY_QUESTION_REPLY = "Please enter a non-empty question."


def answer_question(
    *,
    query: str | None,
    chat_ready: bool,
    uploaded_file,
    settings: DemoSettings,
    slots: PageSlots,
) -> None:
    """Run the queued question, or say why it cannot run yet."""
    if query and query.strip() and chat_ready:
        run_ask(query.strip(), settings=settings, slots=slots)
        return
    if query is not None and not chat_ready:
        paint_status(slots.status, "empty", chat_blocked_user_message(uploaded_file))
        return
    if query is not None:
        paint_status(slots.status, "error", EMPTY_QUESTION_REPLY)


def run_ask(
    question: str,
    *,
    settings: DemoSettings,
    slots: PageSlots,
) -> None:
    """Answer one question: busy screen, look-up, developer panels, saved card.

    Story: the visitor asked; earlier cards stay up while this one is found.
    Steps: start or resume the attempt, go busy, look it up, show developer
    panels, then save the reply.
    Downstream: every branch ends in ``st.rerun()``. ``doc_status`` stays
    ``answering`` until ``paint_idle_answers`` has painted the new card.
    """
    # Each step paints or writes session state; their order is the busy-line contract.
    with log_if_rerun_stops(question):
        # Step 1: a new attempt, or the one a rerun cut off.
        attempt = start_or_resume_attempt(question)
        # Step 2: hide the chips, keep earlier cards, show "answering".
        show_page_as_answering(question, slots=slots)
        with answer_area():
            # Step 3: echo the question with typing dots, and look it up meanwhile.
            typing = show_question_with_typing_dots(question)
            looked_up = run_busy(
                typing,
                lambda: look_up(attempt, settings=settings, total_start=typing.started),
            )
            # Freeze wall time here, before developer panels, same moment as before.
            total_ms = typing.elapsed_ms()
            # Step 4: timings and chunks, developers only.
            show_developer_panels(
                looked_up, question=question, total_ms=total_ms, settings=settings
            )
        # Step 5: save the answer card and repaint the page.
        save_answer_and_repaint(
            looked_up,
            question=question,
            total_ms=total_ms,
            typing=typing,
            slots=slots,
            settings=settings,
        )
