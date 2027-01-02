"""Look up the queued question without painting any other step.

Story: Send already queued the question on the previous fragment pass.
This pass finds the page and writes the answer. The next paint shows the bubble.
"""

from __future__ import annotations

import threading

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from pdf.pdf_panel import DocumentView, render_document
from question.answer_once import finish_ask, user_turn_open
from question.handle import handle_question
from question.models import LookUp, PageSlots
from setup.session import MESSAGES, QUEUED_QUESTION
from setup.settings import DemoSettings, IndexSettings, SourcesSettings
from tour.answer_card import append_chat_message
from tour.answer_card.timing import TypingLine
from tour.chat.input import still_open
from tour.chat.pane_spec import PaneSpec
from tour.chat.save_reply import save_answer_and_repaint

PREP_CONTAINER = "tour_prep"


def run_lookup(spec: PaneSpec, *, settings: DemoSettings) -> None:
    """Look up the queued question this pane owns, then store the reply.

    Story: Send already queued the question. The pane already painted the
    waiting bubble. This run finds the page, writes the answer, and reruns
    so the bubble can become the card.
    Steps: pick the question, drop a closed step, ready the document, record
    the turn, answer the question, then save and repaint.
    Downstream: the next fragment pass paints the answer bubble.
    """
    # Step 1: pick the queued question this pane answers, or stop.
    question = _queued_question_for_pane(spec)
    if not question:
        return
    # Step 2: drop it if its step has closed.
    if _drop_if_step_closed(question, spec.since):
        return
    # The prep container paints document status off-screen. CSS hides tour_prep
    # while the chat pane is on the page.
    with st.container(key=PREP_CONTAINER):
        # Step 3: make sure the document is ready to search.
        doc = _ready_document(settings.index)
        if doc is None:
            return
        # Step 4: record the visitor's question, unless a rerun already did.
        _record_visitor_question(question)
        # Step 5: answer the question.
        answer = handle_question(
            question,
            retrieve_settings=settings.retrieve,
            generate_settings=settings.generate,
        )
        # Step 6: save it and repaint the bubble.
        _save_and_repaint(
            answer,
            question=question,
            doc=doc,
            sources=settings.sources,
        )


def _queued_question_for_pane(spec: PaneSpec) -> str | None:
    """The queued question this pane should answer, or None to skip."""
    question = (st.session_state.get(QUEUED_QUESTION) or "").strip()
    if not question:
        return None
    if spec.question and question != spec.question:
        return None
    return question


def _drop_if_step_closed(question: str, since: int) -> bool:
    """True when this slice already answered the question. Clears the queue."""
    if still_open(question, since):
        return False
    finish_ask(question)
    return True


def _ready_document(index: IndexSettings) -> DocumentView | None:
    """The searchable document, or None when the chat cannot ask yet."""
    doc = render_document(index=index)
    if not doc.chat_ready:
        return None
    return doc


def _record_visitor_question(question: str) -> None:
    """Store the user turn unless a rerun already stored it."""
    if not user_turn_open(st.session_state[MESSAGES], question):
        append_chat_message("user", question)


def _typing_line(started: float) -> TypingLine:
    """Clock and cleanup slots for the reply. The wait UI is already on the page."""
    return TypingLine(
        timer_placeholder=st.empty(),
        typing_slot=st.empty(),
        stop_timer=threading.Event(),
        script_ctx=get_script_run_ctx(),
        started=started,
    )


def _save_and_repaint(
    answer: LookUp,
    *,
    question: str,
    doc: DocumentView,
    sources: SourcesSettings,
) -> None:
    """Store the reply and rerun so the idle pass paints the card."""
    typing = _typing_line(answer.started)
    slots = PageSlots(status=doc.status_slot, chips=st.empty(), answers=st.empty())
    save_answer_and_repaint(
        answer,
        question=question,
        total_ms=answer.total_ms(),
        typing=typing,
        slots=slots,
        sources=sources,
    )
