"""Phase D, answer: the busy screen while one look-up runs.

The chips clear, earlier cards stay, the question is echoed, and the typing
line sits under it. Developers also get a live seconds counter.
"""

from __future__ import annotations

import html
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import streamlit as st
from streamlit.delta_generator import DeltaGenerator
from streamlit.runtime.scriptrunner import (
    ScriptRunContext,
    add_script_run_ctx,
    get_script_run_ctx,
)

from answer.cite import append_chat_message, keep_earlier_answers
from document.status import paint_status
from question.queue import user_turn_open
from setup.session_keys import DEVELOPER_MODE, MESSAGES
from shared.models import LookUp, PageSlots, elapsed_ms
from shared.page_copy import CLIENT_COPY

WORKING_TIMER_TICK_S = 0.12
WORKING_TIMER_JOIN_S = 5.0


@dataclass(frozen=True)
class TypingLine:
    """Placeholders under the question while the look-up runs."""

    timer_placeholder: DeltaGenerator
    typing_slot: DeltaGenerator
    stop_timer: threading.Event
    script_ctx: ScriptRunContext | None
    started: float

    def elapsed_ms(self) -> float:
        """Milliseconds since the typing line opened."""
        return elapsed_ms(self.started)


def show_page_as_answering(question: str, *, slots: PageSlots) -> None:
    """Clear the chips, keep earlier cards, add the user turn, and go busy."""
    slots.chips.empty()
    keep_earlier_answers(slots.answers)
    if not user_turn_open(st.session_state[MESSAGES], question):
        append_chat_message("user", question)
    paint_status(slots.status, "answering", CLIENT_COPY["doc_answering"])


@contextmanager
def answer_area() -> Iterator[None]:
    """The container that holds the echoed question and the typing line."""
    with st.container():
        yield


def show_question_with_typing_dots(question: str) -> TypingLine:
    """Echo the question and put the typing line under it."""
    st.markdown(
        f'<p class="app-answer-q">{html.escape(question)}</p>',
        unsafe_allow_html=True,
    )
    timer_placeholder = st.empty()
    stop_timer = threading.Event()
    script_ctx = get_script_run_ctx()
    started = time.perf_counter()
    typing_slot = st.empty()
    typing_slot.markdown(
        f'<p class="app-typing">{html.escape(CLIENT_COPY["doc_answering"])}'
        '<span class="app-typing-dots"></span></p>',
        unsafe_allow_html=True,
    )
    return TypingLine(
        timer_placeholder=timer_placeholder,
        typing_slot=typing_slot,
        stop_timer=stop_timer,
        script_ctx=script_ctx,
        started=started,
    )


def run_busy(typing: TypingLine, work: Callable[[], LookUp]) -> LookUp:
    """Run the look-up under the busy line; clear it here only when the look-up raised."""
    timer_thread = _start_working_timer(typing)
    try:
        return work()
    finally:
        if timer_thread is not None:
            typing.stop_timer.set()
            timer_thread.join(timeout=WORKING_TIMER_JOIN_S)
        # Clear the busy line only when this try is failing. empty() is a
        # yield point: doing it before the reply is stored lets a second
        # Enter/Ask rerun drop the answer. The success path clears below.
        if sys.exc_info()[0] is not None:
            typing.typing_slot.empty()
            typing.timer_placeholder.empty()


def _start_working_timer(typing: TypingLine) -> threading.Thread | None:
    """Developers get a live seconds counter; visitors only see the typing line."""
    script_ctx = typing.script_ctx
    if script_ctx is not None and st.session_state[DEVELOPER_MODE]:
        timer_thread = threading.Thread(
            target=_working_timer_loop,
            args=(typing,),
            daemon=True,
            name="thinking-timer",
        )
        timer_thread.start()
        return timer_thread
    return None


def _working_timer_loop(typing: TypingLine) -> None:
    if typing.script_ctx is not None:
        add_script_run_ctx(threading.current_thread(), typing.script_ctx)
    t0 = time.perf_counter()
    while not typing.stop_timer.wait(WORKING_TIMER_TICK_S):
        elapsed = time.perf_counter() - t0
        typing.timer_placeholder.caption(f"Working… {elapsed:.1f}s")
