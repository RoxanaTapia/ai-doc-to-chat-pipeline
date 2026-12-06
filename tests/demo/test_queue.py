"""Answer-first demo helpers: copy, preload, headline, highlight, booking."""

from __future__ import annotations

from tests.demo.source import demo_text
from tests.paths import repo_root

from shared.page_copy import (
    CLIENT_COPY,
)

PROJECT_ROOT = repo_root()
DEMO_DIR = PROJECT_ROOT / "apps" / "demo"

SECTION_4_SENTENCE = (
    "This Agreement shall remain in effect for a period of three (3) years "
    "from the date of signing."
)
GOVERNING_LAW_QUOTE = (
    "This Agreement shall be governed by the laws of Spain. "
    "Any dispute arising hereunder shall be resolved exclusively in the courts of Madrid."
)

SAMPLE_NDA = PROJECT_ROOT / "docs" / "product" / "sample-nda.pdf"


def test_ask_path_queues_then_generates_without_write_stream() -> None:
    # Call order: form queues, retrieve and generate run, the busy screen clears the busy line.
    text = demo_text(
        "question/form.py",
        "answer/retrieve/pipeline.py",
        "answer/retrieve/resources.py",
        "answer/retrieve/session.py",
        "answer/look_up.py",
        "answer/generate/generate_step.py",
        "answer/flow.py",
        "answer/busy_screen.py",
        "answer/cite/store_reply.py",
        "answer/cite/cards.py",
    )
    assert "queued_question" in text
    assert "st.write_stream(" not in text
    assert "AskTimeoutError" in text
    assert "run_with_timeout" in text
    assert "_collect_generated_answer" in text
    # finally still clears typing/timer so an uncaught error cannot leave them up.
    assert text.find("run_with_timeout") < text.find("typing_slot.empty()")
    assert text.find("_collect_generated_answer") < text.find("typing_slot.empty()")
    assert 'paint_status(slots.status, "answering"' in text
    assert 'id="app-ask-done"' in text
    assert "ask_paint_id" in text
    assert "Looking through the document" in CLIENT_COPY["doc_answering"]
    assert CLIENT_COPY["doc_timeout"] == ("That took too long, so I stopped. Please ask again.")


def test_followup_keeps_answering_until_cards_paint() -> None:
    """Success path must not paint ready before the post-ask rerun (busy gap)."""
    text = demo_text("answer/cite/store_reply.py", "answer/cite/cards.py")
    success_marker = "eval_chunk_count=None if usage_blocked else len(raw_results),"
    success_at = text.find(success_marker)
    assert success_at != -1
    after_append = text[success_at : success_at + 500]
    assert "st.rerun()" in after_append
    ready_before_rerun = after_append.find('paint_status(status_slot, "ready"')
    rerun_at = after_append.find("st.rerun()")
    assert ready_before_rerun == -1 or ready_before_rerun > rerun_at
    # Idle run releases answering only after answer cards are painted.
    cards_at = text.find("with answers_slot.container()")
    release_at = text.find('doc_status") == "answering"')
    assert cards_at != -1 and release_at != -1 and cards_at < release_at


def test_ask_ui_has_no_form_that_can_flash_missing_submit() -> None:
    """Streamlit 1.54 paints 'Missing Submit Button' while a form hydrates."""
    text = demo_text(
        "app.py",
        "question/form.py",
        "answer/flow.py",
        "answer/busy_screen.py",
        "answer/cite/cards.py",
    )
    assert "st.form(" not in text
    assert "form_submit_button" not in text
    assert 'key="ask_submit"' in text
    assert "pending_question" not in text
    assert "queued_question = chip" not in text
    assert "def _on_chip_click" in text
    assert "on_click=_on_chip_click" in text
    assert "def _render_starter_chips" in text
    assert "shell_ready: bool" in text
    assert 'class="app-chips-reserve"' in text
    assert "_ASK_SHELL_EMITTED_KEY" in text
    assert "slot = st.empty()" in text
    assert "with slot.container()" in text
    assert "should_show_starter_chips(" in text
    assert "chat_ready=chat_ready" in text
    assert "shell_ready=shell_was_ready" in text
    assert "chip_slot = _render_starter_chips(" in text
    assert "slots.chips.empty()" in text
    assert "answers_slot = st.empty()" in text
    assert "def keep_earlier_answers" in text
    assert "keep_earlier_answers(slots.answers)" in text
    assert "_clear_answer_history" not in text
    assert "with answers_slot.container()" in text
    assert text.find("chip_slot = _render_starter_chips") < text.find("slots.chips.empty()")
    assert text.find("answers_slot = st.empty()") < text.find("keep_earlier_answers(slots.answers)")
    assert text.find("slots.chips.empty()") < text.find('paint_status(slots.status, "answering"')
    assert text.find("keep_earlier_answers(slots.answers)") < text.find(
        'paint_status(slots.status, "answering"'
    )
    assert text.find("keep_earlier_answers(slots.answers)") < text.find(
        "with answers_slot.container()"
    )
    assert "Press Enter to apply" not in text
    assert "on_change=_on_ask_box_commit if chat_ready else None" in text
    assert "_continue_queued_ask(queued_question)" in text
    submit_at = text.find('key="ask_submit"')
    continue_at = text.find("_continue_queued_ask(queued_question)")
    assert submit_at != -1 and continue_at != -1 and submit_at < continue_at


def test_show_page_button_label_is_in_the_sources_panel() -> None:
    text = (DEMO_DIR / "answer" / "cite" / "sources_panel.py").read_text(encoding="utf-8")
    assert "def source_chip_label" in text
    assert 'return f"Page {page} · Section {section}"' in text
    assert "click the quote" not in text.lower()
    # The toggle runs in on_click, before an ask rerun can skip the button body.
    assert "on_click=_toggle_page_preview" in text


def test_show_page_click_is_remembered_without_reaching_the_button(monkeypatch) -> None:
    """An ask rerun can skip the button. The click still opens or closes the page."""
    from answer.cite import sources_panel

    class _State(dict):
        def __getattr__(self, name):
            try:
                return self[name]
            except KeyError as exc:
                raise AttributeError(name) from exc

        def __setattr__(self, name, value):
            self[name] = value

    state = _State()

    class _St:
        session_state = state

    monkeypatch.setattr(sources_panel, "st", _St())
    preview_id = "1_0:2:Section 4 - Term"
    sources_panel._toggle_page_preview(preview_id)
    assert state.open_page_preview == preview_id
    sources_panel._toggle_page_preview(preview_id)
    assert state.open_page_preview is None


def test_enter_and_ask_queue_the_same_question_once() -> None:
    """Enter commits the box and Ask clicks. The question is queued one time.

    Also covers Enter on its own: a second commit of the same text (the echo
    rerun) does not queue again. A chip uses this same queue.

    The queue stays until the reply is stored. Popping it when the script
    starts is what dropped a look-up that the Ask click stopped mid-model.
    """
    from question.queue import (
        REPEAT_ASK_WINDOW_S,
        finish_question,
        note_started,
        queue_question,
        reply_is_stored,
        user_turn_open,
    )

    question = "How long does the agreement last?"
    state: dict = {"ask_box": question, "messages": []}
    now = 1_000.0

    # Enter / blur queues. That does not yet mean the look-up has started.
    assert queue_question(state, state["ask_box"], now=now) is True
    assert state.get("_ask_inflight", "") == ""
    # Ask, 50 ms later, text still in the box.
    assert queue_question(state, state["ask_box"], now=now + 0.05) is False
    # Enter again, still inside the window.
    assert queue_question(state, question, now=now + 0.8) is False
    assert state["queued_question"] == question
    assert state["_clear_ask_box"] is True

    # The run starts, then the Ask rerun stops it before the reply is stored.
    note_started(state, question)
    assert state["_ask_inflight"] == question
    assert reply_is_stored(state["messages"], question) is False
    assert queue_question(state, question, now=now + 30) is False
    assert state["queued_question"] == question

    # The user line is already in the transcript. Resume must not add another.
    state["messages"].append({"role": "user", "content": question})
    assert user_turn_open(state["messages"], question) is True
    assert reply_is_stored(state["messages"], question) is False

    # Reply stored. The queue is cleared here, not when the script starts.
    state["messages"].append({"role": "assistant", "content": "3 years"})
    assert reply_is_stored(state["messages"], question) is True
    finish_question(state, question, now=now + 5)
    assert state["_ask_inflight"] == ""
    assert "queued_question" not in state
    assert queue_question(state, question, now=now + 5.1) is False

    # A different question is a new look-up. A chip goes through this too.
    other = "Which law governs this agreement?"
    assert queue_question(state, other, now=now + 5.2) is True
    assert state["queued_question"] == other

    # The same text is allowed again once the window has passed and nothing is pending.
    state.pop("queued_question")
    state["_ask_inflight"] = ""
    state["_last_queued_question"] = (question, now)
    assert queue_question(state, question, now=now + REPEAT_ASK_WINDOW_S) is True

    # An older completed ask of the same text does not count as this turn's reply.
    again = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": "3 years"},
        {"role": "user", "content": question},
    ]
    assert user_turn_open(again, question) is True
    assert reply_is_stored(again, question) is False


def test_stopped_ask_is_logged_and_the_queue_is_not_popped() -> None:
    """A rerun mid-model must be visible in the log, and the question must remain queued."""
    text = demo_text(
        "app.py",
        "question/form.py",
        "answer/flow.py",
        "answer/attempt.py",
        "answer/generate/generate_step.py",
    )
    assert 'pop("queued_question"' not in text
    assert "pop('queued_question'" not in text
    assert "pop(QUEUED_QUESTION" not in text
    assert 'log_ask_stage("interrupted"' in text
    assert 'log_ask_stage("abandoned"' in text
    assert "anthropic_call_start" in text
    assert "anthropic_call_end" in text
    assert "anthropic_timeout" in text
    assert "RerunException" in text
    assert "StopException" in text


def test_ask_button_queues_through_the_same_callback_as_enter() -> None:
    text = demo_text("question/form.py")
    assert "def _on_ask_click" in text
    assert "on_click=_on_ask_click if chat_ready else None" in text
    assert "if submitted and _queue_question" not in text
    assert "return queue_question(st.session_state, text)" in text
