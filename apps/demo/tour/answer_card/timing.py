"""Tour, answer_card: the "Answered in" timing line under each card."""

from __future__ import annotations

import html
import re
import threading
from dataclasses import dataclass

from streamlit.delta_generator import DeltaGenerator
from streamlit.runtime.scriptrunner import ScriptRunContext

from question.models import elapsed_ms

_UNIT_RE = re.compile(r"(\d+(?:\.\d+)?)s\b")


def mark_timing_units(text: str) -> str:
    """Escape a timing caption and keep each seconds unit out of uppercase CSS.

    The line uses the PAGE badge's uppercase style. The ``s`` stays lowercase.
    """
    parts: list[str] = []
    last = 0
    for match in _UNIT_RE.finditer(text or ""):
        parts.append(html.escape(text[last : match.start()]))
        parts.append(html.escape(match.group(1)))
        parts.append('<span class="app-timing__unit">s</span>')
        last = match.end()
    parts.append(html.escape((text or "")[last:]))
    return "".join(parts)


def live_timing_html(question: str, text: str = "") -> str:
    """Timing line the browser fills with the time from the tap to the card.

    The server caption is the first text, so a run without the page script
    still says how long the look-up took. The browser replaces it with the
    time it measured.
    """
    safe_q = html.escape(question or "", quote=True)
    body = mark_timing_units(text) if text else ""
    return f'<p class="app-timing" data-ask-timing="1" data-ask-question="{safe_q}">{body}</p>'


def answer_timing_line(timing: dict[str, float] | None) -> str:
    """Plain timing caption, or empty when there is nothing to show."""
    if not timing or timing.get("total_ms", 0) <= 0:
        return ""
    caption = response_timing_caption(total_ms=timing["total_ms"])
    # Hide a true zero that would still format as 0.00s.
    if caption.startswith("Answered in 0.00s"):
        return ""
    return caption


def response_timing_caption(*, total_ms: float) -> str:
    """Say how long the answer took."""
    return f"Answered in {format_elapsed_ms(total_ms)}"


def format_elapsed_ms(elapsed_ms: float) -> str:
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


@dataclass(frozen=True)
class TypingLine:
    """Clock and cleanup slots for one look-up. The wait bubble is already painted."""

    timer_placeholder: DeltaGenerator
    typing_slot: DeltaGenerator
    stop_timer: threading.Event
    script_ctx: ScriptRunContext | None
    started: float

    def elapsed_ms(self) -> float:
        """Milliseconds since the typing line opened."""
        return elapsed_ms(self.started)
