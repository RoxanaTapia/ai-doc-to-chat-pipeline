"""The chat body: the tip, the empty line, the bubbles, and the suggestions."""

from __future__ import annotations

import html

import streamlit as st

from setup.session_keys import CHAT_TIP_CLOSED
from tour.chat.bubble import answer_bubble, bubble
from tour.chat.icons import bulb
from tour.copy.page_copy import YOUR_TURN_CHIPS

_WAIT = "Reading the document"


def paint_tip(tip: str) -> None:
    """A bar under the header. Closing it only sets a session flag."""
    if st.session_state.get(CHAT_TIP_CLOSED):
        return
    with st.container(key="chat_tip"):
        st.markdown(
            f'<div class="app-tipbar">{bulb()}<p>{html.escape(tip)}</p></div>',
            unsafe_allow_html=True,
        )
        st.button("×", key="chat_tip_close", on_click=_close_tip)


def paint_empty(line: str, *, near_input: bool = False) -> None:
    """Centered prompt. Your turn sits the line just above the field."""
    klass = "app-chat-empty app-chat-empty--ask" if near_input else "app-chat-empty"
    mark = "" if near_input else '<span class="app-chat-empty__icon" aria-hidden="true">?</span>'
    with st.container(border=False, key="tour_chat"):
        st.markdown(
            '<div class="app-chat" data-chat-count="0" data-chat-phase="done" hidden></div>'
            f'<div class="{klass}">{mark}<p>{html.escape(line)}</p></div>',
            unsafe_allow_html=True,
        )


def paint_transcript(turns: list[tuple[str, dict]], pending: str | None) -> None:
    """User bubbles on the right, answer bubbles on the left, oldest first."""
    count = len(turns) + (1 if pending else 0)
    phase = "wait" if pending else "done"
    with st.container(border=False, key="tour_chat"):
        st.markdown(
            (
                f'<div class="app-chat" data-chat-count="{count}" '
                f'data-chat-phase="{phase}" hidden></div>'
            ),
            unsafe_allow_html=True,
        )
        for question, message in turns:
            st.markdown(bubble(question), unsafe_allow_html=True)
            st.markdown(answer_bubble(question, message), unsafe_allow_html=True)
        if pending:
            st.markdown(bubble(pending), unsafe_allow_html=True)
            st.markdown(
                '<div class="app-typing" role="status">'
                '<span class="app-typing__dots" aria-hidden="true">'
                "<span></span><span></span><span></span></span>"
                f'<span class="app-typing__label">{html.escape(_WAIT)}</span>'
                "</div>",
                unsafe_allow_html=True,
            )


def paint_suggestions() -> None:
    """A hover list. The questions are not buttons."""
    lines = "".join(f"<p>{html.escape(step['label'])}</p>" for step in YOUR_TURN_CHIPS)
    st.markdown(
        '<div class="app-suggest">'
        f'<button type="button" class="app-suggest__toggle">{bulb()}Suggested questions</button>'
        f'<div class="app-suggest__pop" role="note">{lines}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def _close_tip() -> None:
    """Hide the tip for this visit. This is not a question."""
    st.session_state[CHAT_TIP_CLOSED] = True
