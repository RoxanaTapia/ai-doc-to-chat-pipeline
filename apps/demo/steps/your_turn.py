"""Step 5: a fresh question. Finish opens the close."""

from __future__ import annotations

import streamlit as st

from answer import answer_question
from answer.cite import paint_idle_answers
from document.page import render_document
from question.form import render_ask_form
from setup.session_keys import MESSAGES, OPEN_PAGE_PREVIEW, YOUR_TURN_FLOOR
from setup.settings import DemoSettings
from shared.models import PageSlots
from shared.page_copy import visitor_not_found

from .panes import render_split, search_note
from .state import DONE, go_to


def render_your_turn(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """A new question. Earlier tour answers stay off this step.

    Story: the visitor asks something the sample can answer.
    Steps: the box, three new questions, the latest card, then Finish.
    Downstream: Finish opens the closing card.
    """
    _remember_floor()
    _highlight_latest()
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    with st.container(key="tour_prep"):
        doc = render_document(settings=settings, show_sidebar=show_sidebar)

    def _body() -> None:
        st.title("Your turn")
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
        topic = _miss_topic()
        if topic:
            st.markdown(search_note(topic), unsafe_allow_html=True)
        paint_idle_answers(
            answers_slot=slots.answers,
            status_slot=slots.status,
            query=ask.query,
            since=int(st.session_state.get(YOUR_TURN_FLOOR) or 0),
            only_latest=True,
        )

    def _action() -> None:
        # Step 1: Finish is the only close control on this step.
        if st.button("Finish →", key="step_finish", type="primary"):
            go_to(DONE)
            st.rerun()

    render_split(_body, _action)


def _remember_floor() -> None:
    """The first visit marks where the tour answers end."""
    if YOUR_TURN_FLOOR not in st.session_state:
        st.session_state[YOUR_TURN_FLOOR] = len(st.session_state.get(MESSAGES) or [])


def _miss_topic() -> str | None:
    """The latest question, when the sample does not cover it."""
    floor = int(st.session_state.get(YOUR_TURN_FLOOR) or 0)
    question = ""
    latest: tuple[str, str] | None = None
    for message in list(st.session_state.get(MESSAGES) or [])[floor:]:
        if message.get("role") == "user":
            question = str(message.get("content") or "")
            continue
        if message.get("role") != "assistant":
            continue
        asked = str(message.get("for_question") or question)
        latest = (asked, str(message.get("content") or ""))
    if latest is None:
        return None
    asked, answer = latest
    if visitor_not_found(answer, asked) is None:
        return None
    return asked.strip().rstrip("?").strip() or "that"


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
