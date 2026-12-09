"""Step 4: a fresh question. Finish opens the close."""

from __future__ import annotations

import streamlit as st

from answer import answer_question
from answer.cite import paint_one_question
from document.page import render_document
from question.form import render_ask_form
from question.queue import queue_question
from setup.session_keys import MESSAGES, OPEN_PAGE_PREVIEW, YOUR_TURN_FLOOR
from setup.settings import DemoSettings
from shared.models import PageSlots
from shared.page_copy import YOUR_TURN_CHIPS, loading_card_html, visitor_not_found

from .actions import pin_actions
from .panes import render_split, search_note, you_ask
from .state import YOURS

_LATEST = "your_turn_latest"


def render_your_turn(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """A new question. The latest exchange stays on screen after every rerun.

    Story: the visitor asks something the sample can answer.
    Steps: the box, the stored turn, then a short row of other questions.
    Downstream: Finish tour opens the closing card.
    """
    _remember_floor()
    _highlight_latest()
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    latest = _stored_latest()

    def _body() -> None:
        st.markdown('<div class="app-your-turn" hidden></div>', unsafe_allow_html=True)
        with st.container(key="tour_prep"):
            doc = render_document(settings=settings, show_sidebar=show_sidebar)
        st.title("Your turn")
        ask = render_ask_form(
            chat_ready=doc.chat_ready,
            uploaded_file=doc.uploaded_file,
            resolved_upload=doc.resolved_upload,
            show_privacy=False,
            ask_primary=True,
            show_chips=latest is None,
            input_first=True,
            model_as_text=True,
            show_loading=latest is None,
        )
        slots = PageSlots(status=doc.status_slot, chips=ask.chip_slot, answers=ask.answers_slot)
        answer_question(
            query=ask.query,
            chat_ready=doc.chat_ready,
            uploaded_file=doc.uploaded_file,
            settings=settings,
            slots=slots,
        )
        # The look-up reruns before it reaches here. This pass paints the stored turn.
        current = _sync_latest()
        _paint_exchange(current)
        if current is not None:
            _paint_try_another()

    render_split(_body, lambda: pin_actions(YOURS))


def _paint_exchange(latest: dict | None) -> None:
    """Question bubble, the loading card, then the answer."""
    if latest is None:
        st.markdown('<div class="app-exchange-wait" hidden></div>', unsafe_allow_html=True)
        return
    question = str(latest.get("question") or "")
    st.markdown(you_ask(question), unsafe_allow_html=True)
    st.markdown(loading_card_html(), unsafe_allow_html=True)
    answer = str(latest.get("answer") or "")
    if visitor_not_found(answer, question) is not None:
        st.markdown(search_note(question), unsafe_allow_html=True)
    else:
        st.markdown('<p class="app-search-note" hidden></p>', unsafe_allow_html=True)
    with st.container(key="your_turn_exchange"):
        paint_one_question(question)


def _paint_try_another() -> None:
    """One horizontal row. The same chip keys as the full list."""
    st.markdown('<p class="app-try-label">Try another:</p>', unsafe_allow_html=True)
    columns = st.columns(len(YOUR_TURN_CHIPS), gap="small")
    for column, step in zip(columns, YOUR_TURN_CHIPS, strict=True):
        with column:
            st.button(
                step["label"],
                key=f"chip_{step['label']}",
                on_click=queue_question,
                args=(st.session_state, step["question"]),
            )


def _remember_floor() -> None:
    """The first visit marks where the tour answers end."""
    if YOUR_TURN_FLOOR not in st.session_state:
        st.session_state[YOUR_TURN_FLOOR] = len(st.session_state.get(MESSAGES) or [])


def _stored_latest() -> dict | None:
    """The last Your turn exchange, from this run's messages or the previous one."""
    found = _latest_from_messages()
    if found is not None:
        return found
    saved = st.session_state.get(_LATEST)
    return saved if isinstance(saved, dict) else None


def _sync_latest() -> dict | None:
    """Write the newest exchange, then return whatever is still stored."""
    found = _latest_from_messages()
    if found is not None:
        st.session_state[_LATEST] = found
        return found
    saved = st.session_state.get(_LATEST)
    return saved if isinstance(saved, dict) else None


def _latest_from_messages() -> dict | None:
    """The last user and assistant pair asked on this step."""
    floor = int(st.session_state.get(YOUR_TURN_FLOOR) or 0)
    question = ""
    found: dict | None = None
    for message in list(st.session_state.get(MESSAGES) or [])[floor:]:
        if message.get("role") == "user":
            question = str(message.get("content") or "")
            continue
        if message.get("role") != "assistant":
            continue
        found = {
            "question": str(message.get("for_question") or question),
            "answer": str(message.get("content") or ""),
        }
    return found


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
        quote = source.get("quote") or source.get("preview") or ""
        st.session_state["cited_page_quote"] = quote
        return
    saved = st.session_state.get(_LATEST)
    if not isinstance(saved, dict):
        st.session_state["highlight_cleared"] = True
        st.session_state["cited_page_number"] = None
        st.session_state["cited_page_quote"] = ""
        st.session_state[OPEN_PAGE_PREVIEW] = None
