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
_BULLET_RE = re.compile(r"^(\s*(?:[-*•]|\d+\.)\s+)(.*)$")
_GLUED_SENTENCE_RE = re.compile(r"^(?P<item>.+?) (?P<sentence>[A-Z][^.!?]{12,}[.!?])$")

EVAL_CHECKLIST_PREVIEW_CHARS = 80


def display_answer_parts(answer: str, quote: str = "") -> tuple[str, str]:
    """Headline plus body, with markup stripped and a quote-number safety net.

    The source quote already shows the cited sentence, so that sentence is
    left out of the answer.
    """
    answer = detach_sentence_after_list(answer)
    headline, body = split_answer_headline(answer)
    headline = strip_headline_markup(headline)
    if quote and headline and not headline_number_in_quote(headline, quote):
        return "", strip_headline_markup(answer)
    if quote:
        if repeats_cited_sentence(headline, quote):
            headline = ""
        body = drop_cited_sentences(body, quote)
    return headline, body


def split_answer_headline(answer: str) -> tuple[str, str]:
    """First short line in large type; the rest stays as supporting text."""
    text = (answer or "").strip()
    if not text:
        return "", ""
    raw = [_HEADING_RE.sub("", line).strip() for line in text.splitlines()]
    filled = [index for index, line in enumerate(raw) if line]
    if not filled:
        return text, ""
    start = filled[0]
    if raw[start].lower() in _SKIP_HEADINGS and len(filled) > 1:
        start = filled[1]
    headline = raw[start]
    remainder = "\n".join(raw[start + 1 :]).strip()
    remainder_lines = [line for line in remainder.splitlines() if line]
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


def detach_sentence_after_list(text: str) -> str:
    """Pull a sentence that was glued onto the last bullet into its own paragraph.

    Story: a list item can swallow the next sentence, so the last bullet reads
    as two thoughts. The sentence belongs under the list.
    Steps: find the last bullet, and when a capitalised sentence is stuck on
    the end, move that sentence below a blank line.
    """
    lines = (text or "").splitlines()
    last = -1
    for index, line in enumerate(lines):
        if _BULLET_RE.match(line):
            last = index
    if last < 0:
        return text or ""
    bullet = _BULLET_RE.match(lines[last])
    if bullet is None:
        return text or ""
    # Step 1: a short item, then a sentence that starts with a capital.
    glued = _GLUED_SENTENCE_RE.match(bullet.group(2).strip())
    if glued is None:
        return text or ""
    item = glued.group("item").strip()
    sentence = glued.group("sentence").strip()
    if item.endswith((".", "!", "?")) or len(item.split()) > 6:
        return text or ""
    # Step 2: the item stays in the list. The sentence follows as a paragraph.
    lines[last] = f"{bullet.group(1)}{item}"
    return "\n".join([*lines[: last + 1], "", sentence, *lines[last + 1 :]])


def headline_needs_two_lines(headline: str) -> bool:
    """True when the one-liner is long or a list, so desktop type can stay short."""
    text = (headline or "").strip()
    if not text:
        return False
    if text[0] in "-*•":
        return True
    if len(text) >= 64:
        return True
    return text.count(",") >= 3


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", (text or "").lower())


def _has_word_run(haystack: list[str], needle: list[str]) -> bool:
    """True when ``needle`` appears in order inside ``haystack``."""
    width = len(needle)
    if width < 6:
        return False
    last = len(haystack) - width
    return any(haystack[index : index + width] == needle for index in range(last + 1))


def repeats_cited_sentence(text: str, quote: str) -> bool:
    """True when ``text`` is the same sentence the source quote already shows.

    A cut quote still counts: the first words of the sentence are enough.
    A short fact such as "3 years" does not.
    """
    spoken = _words(text)
    cited = _words(quote)
    if _has_word_run(cited, spoken[:8]):
        return True
    return _has_word_run(spoken, cited[:8])


def drop_cited_sentences(body: str, quote: str) -> str:
    """Drop body sentences that repeat the source quote."""
    text = (body or "").strip()
    if not text or not (quote or "").strip():
        return text
    kept = [
        part.strip()
        for part in _SENTENCE_RE.split(text)
        if part.strip() and not repeats_cited_sentence(part, quote)
    ]
    return " ".join(kept)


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
    """Pack page excerpts so the source chips can show them later."""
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
