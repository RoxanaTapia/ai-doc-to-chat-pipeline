"""The chat card: header, transcript, suggestions, and the field."""

from __future__ import annotations

import html

import streamlit as st

from tour.chat.input import input_row
from tour.chat.transcript import paint_empty, paint_suggestions, paint_tip, paint_transcript
from tour.copy.pick_sentence import hosted_model_menu
from tour.page.actions import pin_actions
from tour.page.panes import pane_columns
from tour.pdf_view.viewer import render_pdf_viewer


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
    """Right pane: one chat card, the tip, and the model menu. Next sits under the row.

    Story: the visitor reads the document on the left and talks on the right.
    Steps: the viewer, the pinned step button, then the chat card.
    Downstream: Send returns the question for the pane fragment to queue.
    """
    left, right = pane_columns()
    # Step 1: the document.
    with left:
        render_pdf_viewer()
    with right:
        st.markdown(
            '<div class="app-pane-right" hidden></div><div class="app-chat-pane" hidden></div>',
            unsafe_allow_html=True,
        )
        pin_actions(step)
        # Step 2: one chat card.
        return _paint_chat_card(
            turns=turns,
            pending=pending,
            tip=tip,
            suggestions=suggestions,
            field_key=field_key,
            scripted=scripted,
            empty=empty,
        )


def _paint_chat_card(
    *,
    turns: list[tuple[str, dict]],
    pending: str | None,
    tip: str | None,
    suggestions: bool,
    field_key: str,
    scripted: str | None,
    empty: str,
) -> str | None:
    """Header, body, suggestions, and the field. Send returns the question."""
    quiet = not turns and not pending
    with st.container(key="chat_frame"):
        st.markdown(
            frame_head(quiet=quiet, pulse=bool(scripted and quiet)),
            unsafe_allow_html=True,
        )
        if tip:
            paint_tip(tip)
        if quiet:
            paint_empty(empty, near_input=scripted is None)
        else:
            paint_transcript(turns, pending)
        if suggestions:
            paint_suggestions()
        sent = input_row(field_key, scripted=scripted)
        st.markdown(frame_foot(), unsafe_allow_html=True)
    return sent


def frame_head(*, quiet: bool, pulse: bool) -> str:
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


def frame_foot() -> str:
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


def spark() -> str:
    """A small accent starburst."""
    return (
        '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">'
        '<g fill="none" stroke="currentColor" stroke-width="1.35" stroke-linecap="round">'
        '<path d="M8 1.1v3.1M8 11.8v3.1M1.1 8h3.1M11.8 8h3.1"/>'
        '<path d="M3.1 3.1l2.2 2.2M10.7 10.7l2.2 2.2M12.9 3.1l-2.2 2.2M5.3 10.7l-2.2 2.2"/>'
        "</g></svg>"
    )
