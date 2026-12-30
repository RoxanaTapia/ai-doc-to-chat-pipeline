"""The question field shared by the scripted steps and Your turn.

Story: Send is the only way a question leaves the box.
Steps: a scripted step keeps the prepared question. Your turn takes what was typed.
Downstream: the pane fragment queues the returned question.
"""

from __future__ import annotations

import streamlit as st

from setup.session_keys import MESSAGES


def input_row(field_key: str, *, scripted: str | None) -> str | None:
    """One field. Send sits inside it and uses the form submit.

    Story: Send is the only way a question leaves the box.
    Steps: keep the prepared question, or take what was typed, then return it on Send.
    Downstream: the pane fragment queues the returned question.
    """
    form_key = f"chat_form_{field_key}"
    if scripted:
        st.session_state[field_key] = scripted
    with st.form(form_key, border=False, clear_on_submit=scripted is None):
        text = st.text_input(
            "Question",
            key=field_key,
            label_visibility="collapsed",
            disabled=scripted is not None,
            placeholder="Ask about this document",
        )
        sent = st.form_submit_button(
            "Send",
            type="primary",
            disabled=scripted is not None and has_reply(scripted, 0),
        )
    if not sent:
        return None
    if scripted:
        return scripted
    cleaned = (text or "").strip()
    return cleaned or None


def has_reply(question: str, floor: int) -> bool:
    """True once this slice of the transcript has answered the question."""
    return not still_open(question, floor)


def still_open(question: str, floor: int) -> bool:
    """True until this slice of the transcript has a reply for the question."""
    messages = list(st.session_state.get(MESSAGES) or [])[floor:]
    start: int | None = None
    for index, message in enumerate(messages):
        if message.get("role") != "user":
            continue
        if (message.get("content") or "") == question:
            start = index
    if start is None:
        return True
    return not any(message.get("role") == "assistant" for message in messages[start + 1 :])
