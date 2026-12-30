"""One queued question, so Enter and Ask do not start two look-ups."""

from __future__ import annotations

from demo_text import demo_text
from paths import repo_root

from tour.copy.sentences import (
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
    """Ask path queues then generates without write stream."""
    # Call order: chat queues, retrieve and generate run, the reply clears the busy line.
    text = demo_text(
        "ask/answer_once.py",
        "tour/chat/chat.py",
        "tour/chat/transcript.py",
        "tour/chat/answer_queued.py",
        "tour/chat/input.py",
        "ask/retrieve/pipeline.py",
        "ask/retrieve/resources.py",
        "ask/retrieve/session.py",
        "ask/look_up.py",
        "ask/generate/call_model.py",
        "tour/chat/save_reply.py",
        "tour/answer_card/cards.py",
    )
    assert "QUEUED_QUESTION" in text
    assert "st.write_stream(" not in text
    assert "AskTimeoutError" in text
    assert "run_with_timeout" in text
    assert "_collect_generated_answer" in text
    # The stored reply still clears typing/timer so an uncaught error cannot leave them up.
    assert text.find("run_with_timeout") < text.find("typing_slot.empty()")
    assert text.find("_collect_generated_answer") < text.find("typing_slot.empty()")
    assert "ASK_PAINT_ID" in text
    assert "Looking through the document" in CLIENT_COPY["doc_answering"]
    assert CLIENT_COPY["doc_timeout"] == ("That took too long, so I stopped. Please ask again.")


def test_followup_keeps_answering_until_cards_paint() -> None:
    """Success path must not paint ready before the post-ask rerun (busy gap)."""
    text = demo_text("tour/chat/save_reply.py", "tour/chat/chat.py", "tour/chat/transcript.py")
    success_marker = "for_question=question,"
    success_at = text.find(success_marker)
    assert success_at != -1
    after_append = text[success_at : success_at + 800]
    assert "_rerun_after_answer()" in after_append
    ready_before_rerun = after_append.find('paint_status(status_slot, "ready"')
    rerun_at = after_append.find("_rerun_after_answer()")
    assert ready_before_rerun == -1 or ready_before_rerun > rerun_at
    # The next idle pass drops answering only after the queued question is gone.
    assert 'DOC_STATUS) != "answering"' in text
    assert "QUEUED_QUESTION" in text


def test_ask_ui_has_no_form_that_can_flash_missing_submit() -> None:
    """The live chat queues from Send, and a second look-up does not start twice."""
    text = demo_text(
        "app.py",
        "ask/answer_once.py",
        "tour/chat/chat.py",
        "tour/chat/transcript.py",
        "tour/chat/answer_queued.py",
        "tour/chat/input.py",
        "tour/answer_card/cards.py",
    )
    assert "pending_question" not in text
    assert "queued_question = chip" not in text
    assert "def input_row" in text
    assert "st.form_submit_button(" in text
    assert "queue_question(st.session_state, sent)" in text
    assert "Press Enter to apply" not in text
    send_at = text.find("st.form_submit_button(")
    queue_at = text.find("queue_question(st.session_state, sent)")
    assert send_at != -1 and queue_at != -1


def test_show_page_button_label_is_in_the_sources_panel() -> None:
    """Show page button label is in the sources panel."""
    text = (DEMO_DIR / "tour" / "answer_card" / "cards.py").read_text(encoding="utf-8")
    assert "def source_chip_label" in text
    assert 'return f"Page {page} · Section {section}"' in text
    assert "click the quote" not in text.lower()
    # The toggle runs in on_click, before an ask rerun can skip the button body.
    assert "on_click=_toggle_page_preview" in text


def test_show_page_click_is_remembered_without_reaching_the_button(monkeypatch) -> None:
    """An ask rerun can skip the button. The click still opens or closes the page."""
    from tour.answer_card import cards as sources_panel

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
    from ask.answer_once import (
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
        "tour/chat/chat.py",
        "tour/chat/answer_queued.py",
        "ask/generate/call_model.py",
    )
    question = (DEMO_DIR / "ask" / "answer_once.py").read_text(encoding="utf-8")
    assert 'pop("queued_question"' not in text
    assert "pop('queued_question'" not in text
    assert "pop(QUEUED_QUESTION" not in text
    # The queue is cleared only after the reply is stored.
    finish_at = question.find("def finish_question(")
    start_at = question.find("def start_or_resume_attempt(")
    assert finish_at != -1 and start_at != -1 and finish_at < start_at
    assert "pop(QUEUED_QUESTION" in question[finish_at:start_at]
    assert "pop(QUEUED_QUESTION" not in question[:finish_at]
    assert 'log_ask_stage("abandoned"' in question
    assert "anthropic_call_start" in text
    assert "anthropic_call_end" in text
    assert "anthropic_timeout" in text


def test_send_queues_the_question_once() -> None:
    """Send queues the question once."""
    text = demo_text("tour/chat/chat.py", "tour/chat/input.py", "ask/answer_once.py")
    assert "def input_row" in text
    assert "st.form_submit_button(" in text
    assert "queue_question(st.session_state, sent)" in text
    assert "def queue_question(" in text
