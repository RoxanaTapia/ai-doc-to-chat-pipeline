"""The chat card: header, transcript, suggestions, and the field."""

from __future__ import annotations

import html

import streamlit as st

from document.viewer import render_pdf_viewer
from setup.session_keys import CHAT_TIP_CLOSED
from shared.page_copy import YOUR_TURN_CHIPS
from shared.page_lines import hosted_model_menu

from .actions import pin_actions
from .answer_body import answer_bubble, bubble
from .chat_input import input_row
from .icons import bulb, spark
from .panes import pane_columns

_WAIT = "Reading the document"


def paint_pane(
    *,
    step: int,
    turns: list[tuple[str, dict]],
    pending: str | None,
    tip: str | None,
    suggestions: bool,
    field_key: str,
    scripted: str | None,
    empty: str,
) -> str | None:
    """Right pane: one chat card, the tip, and the model menu. Next sits under the row."""
    left, _right = pane_columns()
    with left:
        render_pdf_viewer()
    with _right:
        st.markdown(
            '<div class="app-pane-right" hidden></div><div class="app-chat-pane" hidden></div>',
            unsafe_allow_html=True,
        )
        pin_actions(step)
        quiet = not turns and not pending
        with st.container(key="chat_frame"):
            st.markdown(
                _frame_head(quiet=quiet, pulse=bool(scripted and quiet)),
                unsafe_allow_html=True,
            )
            if tip:
                _paint_tip(tip)
            if quiet:
                _paint_empty(empty, near_input=scripted is None)
            else:
                _paint_transcript(turns, pending)
            if suggestions:
                _paint_suggestions()
            sent = input_row(field_key, scripted=scripted)
            st.markdown(_frame_foot(), unsafe_allow_html=True)
    return sent


def _frame_head(*, quiet: bool, pulse: bool) -> str:
    """Title row. The document stays in the pane beside the chat."""
    quiet_mark = '<div class="app-chat-quiet" hidden></div>' if quiet else ""
    pulse_mark = '<div class="app-send-glow" hidden></div>' if pulse else ""
    return (
        f"{quiet_mark}{pulse_mark}"
        '<div class="app-chat-head">'
        '<span class="app-chat-head__mark" aria-hidden="true">'
        '<svg viewBox="0 0 24 24" width="15" height="15">'
        '<path fill="currentColor" d="M7 3.2h6.2L18 8v11.4c0 .8-.6 1.4-1.4 1.4'
        'H7.4C6.6 20.8 6 20.2 6 19.4V4.6C6 3.8 6.6 3.2 7.4 3.2z"/>'
        '<path fill="var(--app-accent)" d="M13 3.4V8h4.6"/>'
        "</svg></span>"
        '<div class="app-chat-head__main">'
        '<span class="app-chat-head__title">Document Chat</span></div>'
        "</div>"
    )


def _frame_foot() -> str:
    """Privacy on the left, a display-only model menu on the right."""
    menu = hosted_model_menu("anthropic")
    current = html.escape(str(menu["current"]))
    others = "".join(
        f'<p class="is-off" role="option" aria-disabled="true">'
        f"{html.escape(str(name))} <span>available on request</span></p>"
        for name in menu["others"]
    )
    return (
        '<div class="app-chat-foot">'
        '<span class="app-chat-foot__lead">'
        '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true">'
        '<rect x="5" y="11" width="14" height="9" rx="1.6" fill="none" '
        'stroke="#525B6E" stroke-width="1.6"/>'
        '<path fill="none" stroke="#525B6E" stroke-width="1.6" d="M8 11V8a4 4 0 0 1 8 0v3"/>'
        "</svg>"
        "<span>Documents stay private · only relevant passages go to the AI</span>"
        "</span>"
        '<details class="app-model">'
        "<summary>"
        f"{spark()}<span>{current}</span>"
        '<svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true">'
        '<path fill="none" stroke="currentColor" stroke-width="1.6" '
        'stroke-linecap="round" d="M4 6l4 4 4-4"/>'
        "</svg></summary>"
        '<div class="app-model__menu" role="listbox" aria-label="Model">'
        f'<p class="is-on" role="option" aria-selected="true">'
        f'{current} <span aria-hidden="true">✓</span></p>'
        f"{others}"
        "</div></details></div>"
    )


def _close_tip() -> None:
    """Hide the tip for this visit. This is not a question."""
    st.session_state[CHAT_TIP_CLOSED] = True


def _paint_tip(tip: str) -> None:
    """A bar under the header. Closing it only sets a session flag."""
    if st.session_state.get(CHAT_TIP_CLOSED):
        return
    with st.container(key="chat_tip"):
        st.markdown(
            f'<div class="app-tipbar">{bulb()}<p>{html.escape(tip)}</p></div>',
            unsafe_allow_html=True,
        )
        st.button("×", key="chat_tip_close", on_click=_close_tip)


def _paint_empty(line: str, *, near_input: bool = False) -> None:
    """Centered prompt. Your turn sits the line just above the field."""
    klass = "app-chat-empty app-chat-empty--ask" if near_input else "app-chat-empty"
    mark = "" if near_input else '<span class="app-chat-empty__icon" aria-hidden="true">?</span>'
    with st.container(border=False, key="tour_chat"):
        st.markdown(
            '<div class="app-chat" data-chat-count="0" data-chat-phase="done" hidden></div>'
            f'<div class="{klass}">{mark}<p>{html.escape(line)}</p></div>',
            unsafe_allow_html=True,
        )


def _paint_transcript(turns: list[tuple[str, dict]], pending: str | None) -> None:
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


def _paint_suggestions() -> None:
    """A hover list. The questions are not buttons."""
    lines = "".join(f"<p>{html.escape(step['label'])}</p>" for step in YOUR_TURN_CHIPS)
    st.markdown(
        '<div class="app-suggest">'
        f'<button type="button" class="app-suggest__toggle">{bulb()}Suggested questions</button>'
        f'<div class="app-suggest__pop" role="note">{lines}</div>'
        "</div>",
        unsafe_allow_html=True,
    )
