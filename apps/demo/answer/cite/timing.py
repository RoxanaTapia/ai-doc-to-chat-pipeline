"""Phase D, cite: the "Answered in" timing line under each card."""

from __future__ import annotations

import html
import re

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


def answer_timing_line(timing: dict[str, float] | None, *, developer_mode: bool) -> str:
    """Plain timing caption, or empty when there is nothing to show."""
    if not timing or timing.get("total_ms", 0) <= 0:
        return ""
    caption = response_timing_caption(
        total_ms=timing["total_ms"],
        retrieval_ms=timing.get("retrieval_ms", 0.0),
        generation_ms=timing.get("generation_ms", 0.0),
        developer_mode=developer_mode,
    )
    # Hide a true zero that would still format as 0.00s.
    if caption.startswith("Answered in 0.00s"):
        return ""
    return caption


def response_timing_caption(
    *,
    total_ms: float,
    retrieval_ms: float = 0.0,
    generation_ms: float = 0.0,
    developer_mode: bool = False,
) -> str:
    """Say how long the answer took, with a split only in developer mode."""
    total_label = format_elapsed_ms(total_ms)
    if not developer_mode:
        return f"Answered in {total_label}"
    parts = []
    if retrieval_ms > 0:
        parts.append(f"retrieval {format_elapsed_ms(retrieval_ms)}")
    if generation_ms > 0:
        parts.append(f"generation {format_elapsed_ms(generation_ms)}")
    if parts:
        return f"Answered in {total_label} ({' · '.join(parts)})"
    return f"Answered in {total_label}"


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
