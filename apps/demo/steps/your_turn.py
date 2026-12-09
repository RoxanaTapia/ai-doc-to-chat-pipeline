"""Step 5: a fresh question, then a short close."""

from __future__ import annotations

import html

import streamlit as st

from answer import answer_question
from answer.cite import paint_idle_answers
from document.page import render_document
from question.form import render_ask_form
from setup.session_keys import DEMO_FINISHED, MESSAGES, OPEN_PAGE_PREVIEW, YOUR_TURN_FLOOR
from setup.settings import DemoSettings
from shared.models import PageSlots
from shared.page_copy import BOOKING_PAGE_URL, CASE_URL, CLIENT_COPY

from .panes import render_split


def render_your_turn(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """A new question, then the close. Earlier tour answers stay off this step.

    Story: the visitor asks something the sample can answer, then can book a call.
    Steps: the box, three new questions, the latest card, then Finish.
    Downstream: Finish replaces this pane with the booking card.
    """
    _remember_floor()
    _highlight_latest()
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    with st.container(key="tour_prep"):
        doc = render_document(settings=settings, show_sidebar=show_sidebar)
    finished = bool(st.session_state.get(DEMO_FINISHED))

    def _right() -> None:
        st.title("Your turn")
        if finished:
            _paint_finish()
            return
        ask = render_ask_form(
            chat_ready=doc.chat_ready,
            uploaded_file=doc.uploaded_file,
            resolved_upload=doc.resolved_upload,
            show_privacy=True,
            ask_primary=True,
            show_chips=True,
            input_first=True,
            model_as_text=True,
        )
        slots = PageSlots(status=doc.status_slot, chips=ask.chip_slot, answers=ask.answers_slot)
        answer_question(
            query=ask.query,
            chat_ready=doc.chat_ready,
            uploaded_file=doc.uploaded_file,
            settings=settings,
            slots=slots,
        )
        paint_idle_answers(
            answers_slot=slots.answers,
            status_slot=slots.status,
            query=ask.query,
            since=int(st.session_state.get(YOUR_TURN_FLOOR) or 0),
            only_latest=True,
        )
        if st.button("Finish →", key="step_finish", type="primary"):
            st.session_state[DEMO_FINISHED] = True
            st.rerun()

    render_split(_right)


def _remember_floor() -> None:
    """The first visit marks where the tour answers end."""
    if YOUR_TURN_FLOOR not in st.session_state:
        st.session_state[YOUR_TURN_FLOOR] = len(st.session_state.get(MESSAGES) or [])


def _paint_finish() -> None:
    """The close: one teal booking button and the case link."""
    booking = html.escape(BOOKING_PAGE_URL, quote=True)
    case = html.escape(CASE_URL, quote=True)
    prompt = html.escape(CLIENT_COPY["side_card_prompt"])
    action = html.escape(CLIENT_COPY["side_card_action"])
    st.markdown(
        '<aside class="app-finish-card">'
        f"<p>{prompt}</p>"
        '<div class="app-finish-actions">'
        f'<a class="app-finish-book" href="{booking}" target="_blank" '
        f'rel="noopener noreferrer">{action}</a>'
        f'<a class="app-finish-how" href="{case}">How it\'s built</a>'
        "</div>"
        "</aside>",
        unsafe_allow_html=True,
    )


def _highlight_latest() -> None:
    """Highlight only an answer asked on this step. A refusal clears the mark."""
    floor = int(st.session_state.get(YOUR_TURN_FLOOR) or 0)
    messages = list(st.session_state.get(MESSAGES) or [])[floor:]
    for message in reversed(messages):
        if message.get("role") != "assistant":
            continue
        sources = list(message.get("sources") or [])
        if not sources:
            st.session_state["highlight_cleared"] = True
            st.session_state["cited_page_number"] = None
            st.session_state["cited_page_quote"] = ""
            st.session_state[OPEN_PAGE_PREVIEW] = None
            return
        source = sources[0]
        st.session_state["highlight_cleared"] = False
        st.session_state["cited_page_number"] = source.get("page")
        st.session_state["cited_page_quote"] = source.get("quote") or source.get("preview") or ""
        return
    st.session_state["highlight_cleared"] = True
    st.session_state["cited_page_number"] = None
    st.session_state["cited_page_quote"] = ""
    st.session_state[OPEN_PAGE_PREVIEW] = None
