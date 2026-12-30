"""The chat card: header, transcript, suggestions, and the field."""

from __future__ import annotations

import streamlit as st

from document.viewer import render_pdf_viewer
from steps.chat.frame import frame_foot, frame_head
from steps.chat.input import input_row
from steps.chat.transcript import paint_empty, paint_suggestions, paint_tip, paint_transcript
from steps.tour.actions import pin_actions
from steps.tour.panes import pane_columns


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
