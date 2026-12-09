"""Step 4: a question the sample cannot answer, then the tool left open."""

from __future__ import annotations

import streamlit as st

from answer import answer_question
from answer.cite import paint_idle_answers
from document.page import render_document
from document.viewer import render_pdf_viewer
from question.form import render_ask_form
from setup.session_keys import MESSAGES
from setup.settings import DemoSettings
from shared.models import PageSlots
from shared.page_chrome import render_side_card
from shared.page_copy import CLIENT_COPY, STARTER_CHIPS, answered_questions


def render_try_step(*, settings: DemoSettings, show_sidebar: bool) -> None:
    """Suggest the off-topic question, then leave the whole tool open.

    Story: the fee is not in the sample, and the visitor sees that honest no.
    Steps: one filled question until it is answered, then chips, the page, and the card.
    Downstream: the side card is the only Book a call button on the page.
    """
    fee = STARTER_CHIPS[2]
    answered = fee["question"] in answered_questions(st.session_state.get(MESSAGES))
    st.markdown('<div class="app-step-later" hidden></div>', unsafe_allow_html=True)
    st.title("Try one it can't answer")
    if not answered:
        st.markdown(CLIENT_COPY.get("fee_prompt", _FEE_PROMPT))
    doc = render_document(settings=settings, show_sidebar=show_sidebar)
    viewer, chat = st.columns([5, 6], gap="large")
    with viewer:
        render_pdf_viewer()
    with chat:
        ask = render_ask_form(
            chat_ready=doc.chat_ready,
            uploaded_file=doc.uploaded_file,
            resolved_upload=doc.resolved_upload,
            show_privacy=True,
            ask_primary=answered,
            only_label=None if answered else fee["label"],
            primary_label=None if answered else fee["label"],
        )
        slots = PageSlots(status=doc.status_slot, chips=ask.chip_slot, answers=ask.answers_slot)
        answer_question(
            query=ask.query,
            chat_ready=doc.chat_ready,
            uploaded_file=doc.uploaded_file,
            settings=settings,
            slots=slots,
        )
        paint_idle_answers(answers_slot=slots.answers, status_slot=slots.status, query=ask.query)
    if answered:
        render_side_card()


_FEE_PROMPT = "Ask about the penalty fee. It is not in this sample, so the answer should say so."
