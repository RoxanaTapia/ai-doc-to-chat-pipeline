"""Phase C, question: the ask box, the Ask button, the starter chips, and their callbacks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from ai_doc.rag import resolve_llm_provider_name
from document.status import chat_input_placeholder, document_is_indexed
from question.queue import finish_question, queue_question, reply_is_stored
from setup.session_keys import (
    ASK_BOX,
    ASK_SHELL_EMITTED,
    CLEAR_ASK_BOX,
    DEMO_ADVANCE,
    DEMO_STEP,
    DUMMY_GENERATOR_ONLY,
    EMPTY_ASK_HINT,
    MESSAGES,
    QUEUED_QUESTION,
)
from shared.page_chrome import model_menu_html
from shared.page_copy import (
    CLIENT_COPY,
    YOUR_TURN_CHIPS,
    answered_questions,
    loading_card_html,
    model_privacy_row_html,
    privacy_line_html,
    should_show_starter_chips,
)
from shared.runtime import drop_answer


def finish_ask(question: str) -> None:
    """The reply is stored. A late second Enter or Ask of this text stays quiet."""
    ctx = get_script_run_ctx()
    session_id = str(getattr(ctx, "session_id", "") or "")
    drop_answer((session_id, (question or "").strip()))
    finish_question(st.session_state, question)


@dataclass(frozen=True)
class AskForm:
    """What the answer phase needs from the ask form."""

    query: str | None
    chip_slot: Any
    answers_slot: Any


def _queue_question(text: str) -> bool:
    """Remember a question to run on the next pass.

    Enter, Ask, and a starter chip all come through here. The same text is
    ignored while it is pending or within a couple of seconds, so a blur and
    a button click cannot start two look-ups.
    """
    if st.session_state.get(DEMO_STEP) == 2:
        st.session_state[DEMO_ADVANCE] = True
    return queue_question(st.session_state, text)


def _on_chip_click(question: str) -> None:
    """Queue in the widget callback so busy UI lands on the same run as typed Enter."""
    _queue_question(question)


def _on_ask_box_commit() -> None:
    """Queue on Enter or blur. Ask uses this same queue."""
    if not document_is_indexed():
        return
    _queue_question(st.session_state.get(ASK_BOX) or "")


def _on_ask_click() -> None:
    """Queue on the Ask button. An empty box shows a hint and does not jump."""
    if not document_is_indexed():
        return
    text = (st.session_state.get(ASK_BOX) or "").strip()
    if not text:
        st.session_state[EMPTY_ASK_HINT] = True
        return
    st.session_state[EMPTY_ASK_HINT] = False
    _queue_question(text)


def _continue_queued_ask(already_taken: str | None) -> None:
    """If a callback queued after we read the queue, rerun so that pass can look it up."""
    if already_taken:
        return
    if st.session_state.get(QUEUED_QUESTION):
        st.rerun()


def _take_queued_question(*, chat_ready: bool) -> str | None:
    """Clear the box after a queued ask, and drop a queue whose reply is already stored.

    Leave the question queued until the reply is stored. Clicking Ask reruns
    the script and stops the pass that is inside the model call. The next pass
    still has the question, so it can finish that look-up once.
    """
    if st.session_state.pop(CLEAR_ASK_BOX, False):
        st.session_state[ASK_BOX] = ""
    queued_question = (st.session_state.get(QUEUED_QUESTION) or "").strip() or None
    if (
        queued_question
        and chat_ready
        and reply_is_stored(st.session_state[MESSAGES], queued_question)
    ):
        finish_ask(queued_question)
        queued_question = None
    return queued_question


def _paint_privacy_line() -> None:
    """One lock line. There is no privacy dialog on the tour."""
    st.markdown(_meta_rows(show_privacy=True, show_model=False), unsafe_allow_html=True)


def _paint_meta_rows(*, show_privacy: bool) -> None:
    """The model and the privacy line, one muted row each, under the chips."""
    st.markdown(_meta_rows(show_privacy=show_privacy, show_model=True), unsafe_allow_html=True)


def _meta_rows(*, show_privacy: bool, show_model: bool) -> str:
    """Two compact rows. The icons are inline so they stay with the sentence."""
    rows = []
    if show_model:
        rows.append(
            '<p class="app-meta__row app-model-line">'
            '<span class="app-meta__icon" aria-hidden="true">'
            '<svg viewBox="0 0 24 24" width="16" height="16">'
            '<rect x="5" y="7" width="14" height="10" rx="2" fill="none" '
            'stroke="currentColor" stroke-width="1.6"/>'
            '<path d="M9 7V5h6v2" fill="none" stroke="currentColor" stroke-width="1.6"/>'
            "</svg></span>"
            "<span>Claude in this demo · OpenAI, Grok or Mistral (EU) on request</span>"
            "</p>"
        )
    if show_privacy:
        rows.append(privacy_line_html())
    return f'<div class="app-meta">{"".join(rows)}</div>'


def _render_ask_box(
    *,
    chat_ready: bool,
    uploaded_file,
    resolved_upload,
    ask_primary: bool,
    show_privacy: bool,
    model_as_text: bool = False,
    show_loading: bool = False,
) -> None:
    """The question, the model menu, and Ask on one line.

    Story: typing is the filled action. The menu shows Claude and does not switch.
    Steps: the field, the menu, Ask, then the empty-box hint when it is needed.
    """
    st.markdown('<p class="app-ask-mark">Ask</p>', unsafe_allow_html=True)
    # Step 1: the field. Your turn uses a sentence instead of a menu.
    provider = resolve_llm_provider_name(dummy_mode=st.session_state[DUMMY_GENERATOR_ONLY])
    if model_as_text:
        _paint_text_model_row(
            chat_ready=chat_ready,
            uploaded_file=uploaded_file,
            resolved_upload=resolved_upload,
            ask_primary=ask_primary,
            show_loading=show_loading,
        )
        return
    field_col, model_col, ask_col = st.columns([5, 2.1, 1.2], gap="small")
    with field_col:
        st.text_input(
            "Question",
            key=ASK_BOX,
            placeholder=chat_input_placeholder(
                uploaded_file=uploaded_file,
                resolved_upload=resolved_upload,
            ),
            label_visibility="collapsed",
            disabled=not chat_ready,
            on_change=_on_ask_box_commit if chat_ready else None,
        )
    with model_col:
        st.markdown(model_menu_html(provider), unsafe_allow_html=True)
    with ask_col:
        st.button(
            CLIENT_COPY["ask_button"],
            key="ask_submit",
            type="primary" if ask_primary else "secondary",
            disabled=not chat_ready,
            on_click=_on_ask_click if chat_ready else None,
        )
    if show_privacy:
        _paint_privacy_line()
    # Step 2: a plain hint. It does not open a dialog.
    if st.session_state.get(EMPTY_ASK_HINT):
        st.markdown(
            f'<p class="app-empty-hint">{CLIENT_COPY["empty_ask_hint"]}</p>',
            unsafe_allow_html=True,
        )


def _paint_text_model_row(
    *,
    chat_ready: bool,
    uploaded_file,
    resolved_upload,
    ask_primary: bool,
    show_loading: bool = False,
) -> None:
    """The field and Ask on one line, then the model pill and the privacy line."""
    field_col, ask_col = st.columns([5, 1.2], gap="small")
    with field_col:
        st.text_input(
            "Question",
            key=ASK_BOX,
            placeholder=chat_input_placeholder(
                uploaded_file=uploaded_file,
                resolved_upload=resolved_upload,
            ),
            label_visibility="collapsed",
            disabled=not chat_ready,
            on_change=_on_ask_box_commit if chat_ready else None,
        )
    with ask_col:
        st.button(
            CLIENT_COPY["ask_button"],
            key="ask_submit",
            type="primary" if ask_primary else "secondary",
            disabled=not chat_ready,
            on_click=_on_ask_click if chat_ready else None,
        )
    st.markdown(model_privacy_row_html(), unsafe_allow_html=True)
    if show_loading:
        st.markdown(loading_card_html(), unsafe_allow_html=True)
    if st.session_state.get(EMPTY_ASK_HINT):
        st.markdown(
            f'<p class="app-empty-hint">{CLIENT_COPY["empty_ask_hint"]}</p>',
            unsafe_allow_html=True,
        )


def _render_starter_chips(
    *,
    chat_ready: bool,
    query: str | None,
    shell_ready: bool,
    only_label: str | None = None,
    primary_label: str | None = None,
    show_chips: bool = True,
):
    """Paint starter chips in a replaceable slot; empty until chat is ready.

    Always occupy this slot with ``st.empty()`` so a chip click (or the
    look-up pass) can clear the previous buttons before slow work starts.
    Without the placeholder, Streamlit keeps last-run chips on screen,
    greyed, under "Looking through the document…".

    Chips are emitted only after a prior run has already painted the hero and
    question input (``shell_ready``). A CSS gate is not enough: theme CSS
    arrives via ``st.markdown`` after early deltas, so chip widgets must not
    exist in the first paint stream. The reserve placeholder keeps height
    stable on that shell-only pass.
    """
    slot = st.empty()
    if not show_chips or not should_show_starter_chips(
        st.session_state[MESSAGES], query, chat_ready=chat_ready
    ):
        return slot
    # Chips paint with the ask box. A second pass used to move them after the header.
    del shell_ready
    with slot.container():
        _paint_chip_buttons(only_label=only_label, primary_label=primary_label)
    return slot


def _paint_chip_buttons(*, only_label: str | None, primary_label: str | None) -> None:
    """All three sample questions. A check appears after each one is asked.

    Story: the chips stay put, including the one the document cannot answer.
    Steps: mark the row, then paint each chip.
    """
    st.markdown(
        '<div class="app-chips-reserve" hidden></div><div class="app-chip-mark" hidden></div>',
        unsafe_allow_html=True,
    )
    asked = answered_questions(st.session_state[MESSAGES])
    # Step 1: every chip, every time. None of them is the filled Ask button.
    for step in YOUR_TURN_CHIPS:
        if only_label and step["label"] != only_label:
            continue
        mark = "✓ " if step["question"] in asked else ""
        st.button(
            f"{mark}{step['label']}",
            key=f"chip_{step['label']}",
            type="primary" if step["label"] == primary_label else "secondary",
            on_click=_on_chip_click,
            args=(step["question"],),
        )


def render_ask_form(
    *,
    chat_ready: bool,
    uploaded_file,
    resolved_upload,
    show_privacy: bool = False,
    ask_primary: bool = True,
    only_label: str | None = None,
    primary_label: str | None = None,
    show_chips: bool = True,
    show_input: bool = True,
    input_first: bool = False,
    model_as_text: bool = False,
    show_loading: bool = False,
) -> AskForm:
    """Paint the question input and chips, and hand back the question to run.

    Story: Enter, Ask, and a chip all queue through one callback, and this
    pass reads that queue once.
    Steps: take the queued question, paint the box and button, continue a
    late callback, paint the chips, then reserve the answers slot.
    Downstream: the answer phase empties ``chip_slot`` and fills
    ``answers_slot`` before slow work starts.
    """
    # Step 1: read the queue before the widgets exist.
    queued_question = _take_queued_question(chat_ready=chat_ready)
    # Step 2: Enter and Ask queue in callbacks before this script pops the question.
    # If a callback instead fires when the widget is created, after that pop,
    # continue so the next pass runs the look-up.
    _continue_queued_ask(queued_question)
    query = (queued_question or "").strip() or None
    # Step 4: the ask shell (hero already above + this input) must exist for one
    # full run before chip widgets are created, so they cannot paint ahead of the header.
    shell_was_ready = _note_shell_emitted()

    # Same slot every run. Empty until the document is indexed; emptied again
    # before look-up so last-run chips cannot linger as stale widgets.
    def _box() -> None:
        if not show_input:
            return
        # Step 6: the question box sits under the chat, inside the same column.
        with st.container(key="ask_dock"):
            _render_ask_box(
                chat_ready=chat_ready,
                uploaded_file=uploaded_file,
                resolved_upload=resolved_upload,
                ask_primary=ask_primary,
                show_privacy=show_privacy,
                model_as_text=model_as_text,
                show_loading=show_loading,
            )

    if input_first:
        _box()
        if show_chips:
            st.markdown(
                '<p class="app-chip-caption">Or pick a common question</p>',
                unsafe_allow_html=True,
            )
    chip_slot = _render_starter_chips(
        chat_ready=chat_ready,
        query=query,
        shell_ready=shell_was_ready,
        only_label=only_label,
        primary_label=primary_label,
        show_chips=show_chips,
    )
    # Step 5: answer cards live in a replaceable slot so a second ask can clear the
    # previous page badge, quote, and Show page before slow work starts.
    # Without this, Streamlit keeps last-run sources at full contrast under
    # "Looking through the document…".
    answers_slot = st.empty()
    if not input_first:
        _box()
    del shell_was_ready
    return AskForm(query=query, chip_slot=chip_slot, answers_slot=answers_slot)


def _note_shell_emitted() -> bool:
    """True when an earlier run already painted the hero and the question input."""
    shell_was_ready = bool(st.session_state.get(ASK_SHELL_EMITTED))
    st.session_state[ASK_SHELL_EMITTED] = True
    return shell_was_ready


def _rerun_for_first_chips(*, chat_ready: bool, shell_was_ready: bool, query: str | None) -> None:
    """The shell-only pass reruns once so the chips can paint under the header."""
    if (
        chat_ready
        and not shell_was_ready
        and should_show_starter_chips(st.session_state[MESSAGES], query, chat_ready=True)
    ):
        st.rerun()
