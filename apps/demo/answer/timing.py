"""Phase D, answer: the "Answered in" timing line under each card."""

from __future__ import annotations

import html

import streamlit as st

from setup.session_keys import LAST_RESPONSE_TIMING


def _live_timing_html(question: str, text: str = "") -> str:
    """Timing line the browser fills with the time from the tap to the card.

    The server caption is the first text, so a run without the page script
    still says how long the look-up took. The browser replaces it with the
    time it measured.
    """
    safe_q = html.escape(question or "", quote=True)
    body = html.escape(text) if text else ""
    return f'<p class="app-timing" data-ask-timing="1" data-ask-question="{safe_q}">{body}</p>'


def _answer_timing_line(timing: dict[str, float] | None, *, developer_mode: bool) -> str:
    """Plain timing caption, or empty when there is nothing to show."""
    if not timing or timing.get("total_ms", 0) <= 0:
        return ""
    caption = _response_timing_caption(
        total_ms=timing["total_ms"],
        retrieval_ms=timing.get("retrieval_ms", 0.0),
        generation_ms=timing.get("generation_ms", 0.0),
        developer_mode=developer_mode,
    )
    # Hide a true zero that would still format as 0.00s.
    if caption.startswith("Answered in 0.00s"):
        return ""
    return caption


def _response_timing_caption(
    *,
    total_ms: float,
    retrieval_ms: float = 0.0,
    generation_ms: float = 0.0,
    developer_mode: bool = False,
) -> str:
    """Say how long the answer took, with a split only in developer mode."""
    total_label = _format_elapsed_ms(total_ms)
    if not developer_mode:
        return f"Answered in {total_label}"
    parts = []
    if retrieval_ms > 0:
        parts.append(f"retrieval {_format_elapsed_ms(retrieval_ms)}")
    if generation_ms > 0:
        parts.append(f"generation {_format_elapsed_ms(generation_ms)}")
    if parts:
        return f"Answered in {total_label} ({' · '.join(parts)})"
    return f"Answered in {total_label}"


def _format_elapsed_ms(elapsed_ms: float) -> str:
    """Turn milliseconds into a short caption."""
    seconds = max(0.0, elapsed_ms / 1000.0)
    if seconds < 60:
        # Sub-0.1s refusals (context guard, no model call) must not read as 0.0s.
        if seconds < 0.1:
            return f"{seconds:.2f}s"
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    rem = int(round(seconds % 60))
    if rem == 60:
        minutes += 1
        rem = 0
    return f"{minutes}m {rem}s" if rem else f"{minutes}m"


def _remember_response_timing(timing: dict[str, float] | None) -> None:
    """Store the last timing so the caption can show it after a rerun."""
    if timing and timing.get("total_ms", 0) > 0:
        st.session_state[LAST_RESPONSE_TIMING] = timing


def _answer_timing_html(timing: dict[str, float] | None, *, developer_mode: bool) -> str:
    """HTML for the timing caption, or empty when there is nothing to show."""
    caption = _answer_timing_line(timing, developer_mode=developer_mode)
    if not caption:
        return ""
    return f'<p class="app-timing">{html.escape(caption)}</p>'


def _render_answer_timing(timing: dict[str, float] | None, *, developer_mode: bool) -> None:
    """Put the timing caption under the answer, not inside it."""
    caption = _answer_timing_line(timing, developer_mode=developer_mode)
    if caption:
        st.markdown(
            f'<p class="app-timing">{html.escape(caption)}</p>',
            unsafe_allow_html=True,
        )
