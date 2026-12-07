"""Phase D, cite: plain-text helpers for the headline, panel titles, and source payloads."""

from __future__ import annotations

import re

from ai_doc.rag.answer.sources import build_sources_payload as rag_build_sources_payload
from ai_doc.rag.chunking.chunk import Chunk

_HEADING_RE = re.compile(r"^#{1,6}\s+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_SKIP_HEADINGS = frozenset({"summary", "details"})
_EMPHASIS_RE = re.compile(r"(\*\*|__)(.*?)\1|([*_])(.*?)\3")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")

EVAL_CHECKLIST_PREVIEW_CHARS = 80


def display_answer_parts(answer: str, quote: str = "") -> tuple[str, str]:
    """Headline plus body, with markup stripped and a quote-number safety net."""
    headline, body = split_answer_headline(answer)
    headline = strip_headline_markup(headline)
    if quote and headline and not headline_number_in_quote(headline, quote):
        return "", strip_headline_markup(answer)
    return headline, body


def split_answer_headline(answer: str) -> tuple[str, str]:
    """First short line in large type; the rest stays as supporting text."""
    text = (answer or "").strip()
    if not text:
        return "", ""
    lines = [_HEADING_RE.sub("", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return text, ""
    if lines[0].lower() in _SKIP_HEADINGS and len(lines) > 1:
        lines = lines[1:]
    headline, remainder_lines = lines[0], lines[1:]
    remainder = "\n".join(remainder_lines).strip()
    if remainder_lines and remainder_lines[0].lower() in _SKIP_HEADINGS:
        remainder = "\n".join(remainder_lines[1:]).strip()
    if len(headline) > 80 and not remainder:
        parts = _SENTENCE_RE.split(text, maxsplit=1)
        if len(parts) == 2 and len(parts[0]) <= 120:
            return parts[0].strip(), parts[1].strip()
    return headline, remainder


def strip_headline_markup(text: str) -> str:
    """Drop markdown emphasis so the big one-liner reads as plain type."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    previous = None
    while previous != cleaned:
        previous = cleaned
        cleaned = _EMPHASIS_RE.sub(lambda match: match.group(2) or match.group(4) or "", cleaned)
    return cleaned.strip()


def headline_number_in_quote(headline: str, quote: str) -> bool:
    """False when the one-liner names a number the quote does not contain."""
    numbers = _NUMBER_RE.findall(headline or "")
    if not numbers:
        return True
    haystack = quote or ""
    return all(number in haystack for number in numbers)


def build_sources_payload(
    retrieved_docs: list[Chunk],
    *,
    query: str | None = None,
    answer: str | None = None,
    display_max: int,
    preview_chars: int,
) -> list[dict]:
    """Pack page excerpts so the Sources expander can show them later."""
    return rag_build_sources_payload(
        retrieved_docs,
        query=query,
        answer=answer,
        display_max=display_max,
        preview_chars=preview_chars,
        checklist_preview_chars=EVAL_CHECKLIST_PREVIEW_CHARS,
    )


def paired_turns(messages: list[dict]) -> list[tuple[dict | None, dict]]:
    """Group chat history into (question, answer) pairs for answer cards."""
    pairs: list[tuple[dict | None, dict]] = []
    pending_user: dict | None = None
    for message in messages:
        if message.get("role") == "user":
            pending_user = message
            continue
        if message.get("role") == "assistant":
            pairs.append((pending_user, message))
            pending_user = None
    return pairs


def question_preview(text: str, max_len: int = 52) -> str:
    """Shorten the question so a Sources title still fits."""
    one_line = " ".join((text or "").split())
    if len(one_line) <= max_len:
        return one_line
    return one_line[: max_len - 1].rstrip() + "…"


def dev_panel_title(base: str, *, preview: str | None, fallback: str) -> str:
    """Give each developer expander its own label, since Streamlit has no expander key.

    Story: two expanders on one page need different titles.
    Steps: shorten the question, or use the fallback when it is blank.
    Downstream: the developer panels pass this string as the expander label.
    """
    text = (preview or "").strip()
    # Step 1: a real question is shortened so the title still fits.
    if text:
        return f"{base}: {question_preview(text, max_len=40)}"
    # Step 2: a missing question keeps the panel identifiable.
    return f"{base}: {fallback}"


def sources_panel_title(message: dict) -> str:
    """Name the Sources expander after the question it answers."""
    preview = message.get("for_question")
    if preview:
        return f"Sources: {preview}"
    return "Sources: this answer"
