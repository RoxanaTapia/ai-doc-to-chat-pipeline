"""How one answer is drawn: the lead line, the rest, and Show more.

Story: the visitor reads a short lead, then the rest, then the page that supports it.
Steps: split the answer, draw the page pill when there is a source, then the foot.
Downstream: a page badge click is handled in the browser, not here.
"""

from __future__ import annotations

import html
import re

import streamlit as st

from setup.session_keys import INDEXED_DOC_STATS
from tour.answer.answer_text import display_answer_parts, sources_the_answer_uses
from tour.answer.sources_panel import highlighted_quote_html, source_chip_label
from tour.answer.timing import answer_timing_line
from tour.copy.page_lines import checked_all_pages_note, visitor_not_found

_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*\S)\s*$")
_ABBREV_RE = re.compile(r"(?i)^(?:e\.g|i\.e|sec|mr|mrs|ms|dr|no|fig|vs|etc|approx|jr|sr|st)\.$")
_REST_CLAMP = 180


def bubble(question: str) -> str:
    """The visitor's question, on the right."""
    safe = html.escape(question)
    return f'<div class="app-you-ask"><p class="app-you-ask__q">{safe}</p></div>'


def answer_bubble(question: str, message: dict) -> str:
    """One white bubble: lead, body, page pill, then source and timing once.

    Story: the visitor reads a short lead, then the rest, then the page that supports it.
    Steps: the body, the page pill when there is a source, then the foot.
    Downstream: a page badge click is handled in the browser, not here.
    """
    answer = str(message.get("content") or "")
    sources = list(message.get("sources") or [])
    stats = st.session_state.get(INDEXED_DOC_STATS) or {}
    page_count = int(stats.get("text_pages") or stats.get("pages") or 0)
    blank = int(stats.get("blank_pages") or 0) > 0
    not_found = visitor_not_found(answer, question, refusal=bool(message.get("refusal")))
    shown = [] if not_found else sources_the_answer_uses(sources, answer)
    # Step 1: the lead and the rest.
    parts = [_body_html(_shown_body(answer, question, shown, not_found))]
    # Step 2: the page pill, when the answer uses a source.
    if shown:
        parts.append(_page_badge(shown[0]))
    # Step 3: source and timing once.
    parts.append(_foot_html(question, message, shown, page_count, blank, bool(not_found)))
    return f'<div class="app-answer-bubble">{"".join(parts)}</div>'


def _shown_body(answer: str, question: str, shown: list[dict], not_found: str | None) -> str:
    """The visitor-facing body. A refusal uses the not-found line."""
    quote = (shown[0].get("preview") if shown else "") or ""
    _, body = display_answer_parts(answer, quote)
    if not_found:
        return not_found
    return body


def _page_badge(source: dict) -> str:
    """The page pill. A click jumps the viewer in the browser."""
    page = html.escape(str(source.get("page") or ""), quote=True)
    label = html.escape(source_chip_label(source))
    return f'<button type="button" class="app-page-badge" data-pdf-jump="{page}">{label}</button>'


def _body_html(body: str) -> str:
    """First sentence is the lead. The rest stays smaller, clamped when it is long."""
    blocks = [part.strip() for part in re.split(r"\n\s*\n", (body or "").strip()) if part.strip()]
    if not blocks:
        return ""
    if all(_is_bullet_block(block) for block in blocks):
        return "".join(_block_html(block) for block in blocks)
    prose = " ".join(block for block in blocks if not _is_bullet_block(block))
    lead, rest = _lead_and_rest(prose)
    parts: list[str] = []
    if lead:
        parts.append(f'<p class="app-answer-bubble__lead">{html.escape(lead)}</p>')
    if rest:
        parts.append(_rest_html(rest))
    parts.extend(_block_html(block) for block in blocks if _is_bullet_block(block))
    return "".join(parts)


def _is_bullet_block(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return bool(lines) and all(_BULLET_RE.match(line) for line in lines)


def _lead_and_rest(text: str) -> tuple[str, str]:
    """Split after the first real sentence. Skip abbreviations and decimals."""
    raw = " ".join((text or "").split())
    if not raw:
        return "", ""
    for index, char in enumerate(raw):
        if char not in ".!?":
            continue
        if char == "." and _is_decimal(raw, index):
            continue
        if char == "." and _is_abbrev(raw, index):
            continue
        rest = raw[index + 1 :]
        if not rest.strip():
            return raw, ""
        if re.match(r"\s+\S", rest) and rest.lstrip()[:1].isupper():
            return raw[: index + 1].strip(), rest.strip()
    return raw, ""


def _is_decimal(text: str, index: int) -> bool:
    return (
        index > 0
        and index + 1 < len(text)
        and text[index - 1].isdigit()
        and text[index + 1].isdigit()
    )


def _is_abbrev(text: str, index: int) -> bool:
    start = index
    while start > 0 and (text[start - 1].isalpha() or text[start - 1] == "."):
        start -= 1
    return _ABBREV_RE.match(text[start : index + 1]) is not None


def _rest_html(rest: str) -> str:
    """Clamp a long remainder. Show more opens in the page, with no rerun."""
    safe = html.escape(rest)
    if len(rest) <= _REST_CLAMP:
        return f'<p class="app-answer-bubble__rest">{safe}</p>'
    return (
        '<div class="app-answer-rest">'
        f'<p class="app-answer-bubble__rest app-answer-bubble__rest--clamp">{safe}</p>'
        '<details class="app-answer-more"><summary>Show more</summary></details>'
        "</div>"
    )


def _block_html(block: str) -> str:
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    items = [_BULLET_RE.match(line) for line in lines]
    if lines and all(items):
        lis = "".join(f"<li>{html.escape(match.group(1))}</li>" for match in items if match)
        return f'<ul class="app-answer-bubble__list">{lis}</ul>'
    return "".join(f"<p>{html.escape(line)}</p>" for line in lines)


def _foot_html(
    question: str,
    message: dict,
    shown: list[dict],
    page_count: int,
    blank: bool,
    refusal: bool,
) -> str:
    """Show source, when there is a passage, and this answer's timing once."""
    caption = answer_timing_line(message.get("timing"), developer_mode=False)
    safe_q = html.escape(question, quote=True)
    timing = (
        f'<span class="app-answer-foot__dot" aria-hidden="true">·</span>'
        f'<span class="app-timing--chat" data-ask-timing="1" data-ask-question="{safe_q}">'
        f"{html.escape(caption)}</span>"
        if caption
        else ""
    )
    if shown:
        quote = highlighted_quote_html(
            shown[0].get("preview") or "",
            str(message.get("content") or ""),
        )
        return (
            '<div class="app-answer-foot">'
            '<details class="app-source-more"><summary>Show source</summary>'
            f'<blockquote class="app-inline-quote">{quote}</blockquote></details>'
            f"{timing}</div>"
        )
    note = html.escape(checked_all_pages_note(page_count, any_blank=blank)) if refusal else ""
    if note:
        return (
            '<div class="app-answer-foot">'
            f'<span class="app-answer-foot__note">{note}</span>'
            f"{timing}</div>"
        )
    return f'<div class="app-answer-foot">{timing}</div>' if timing else ""
