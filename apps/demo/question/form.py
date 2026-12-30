"""Phase C, question: finish one ask once the reply is stored."""

from __future__ import annotations

import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from question.queue import finish_question
from shared.runtime import drop_answer


def finish_ask(question: str) -> None:
    """The reply is stored. A late second Enter or Ask of this text stays quiet."""
    ctx = get_script_run_ctx()
    session_id = str(getattr(ctx, "session_id", "") or "")
    drop_answer((session_id, (question or "").strip()))
    finish_question(st.session_state, question)
