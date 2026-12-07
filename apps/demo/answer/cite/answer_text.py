"""Phase D, cite: plain-text helpers for the headline, panel titles, and source payloads."""

from __future__ import annotations

import re

from ai_doc.rag.answer.sources import build_sources_payload as rag_build_sources_payload
from ai_doc.rag.chunking.chunk import Chunk

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_EMPHASIS_RE = re.compile(r"(\*\*|__)(.*?)\1|([*_])(.*?)\3")
_SHORT_FACT_WORDS = 12
_CONTENT_WORD_RE = re.compile(r"[a-z0-9']+")
_OVERLAP_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "shall",
        "that",
        "the",
        "this",
        "to",
        "with",
    }
)
_BULLET_RE = re.compile(r"^(\s*(?:[-*•]|\d+\.)\s+)(.*)$")
_GLUED_SENTENCE_RE = re.compile(r"^(?P<item>.+?) (?P<sentence>[A-Z][^.!?]{12,}[.!?])$")

EVAL_CHECKLIST_PREVIEW_CHARS = 80


def display_answer_parts(answer: str, quote: str = "") -> tuple[str, str]:
    """The answer as body text. There is no headline.

    Story: every answer is normal text, in full. A short fact is the first
    sentence. The source quote already shows the cited sentence, so that
    sentence is left out of the answer.
    Steps: unstick a sentence glued onto the last bullet, strip emphasis,
    then drop sentences the quote already shows.
    """
    text = strip_headline_markup(detach_sentence_after_list(answer))
    if quote:
        text = drop_cited_sentences(text, quote)
    return "", text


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


def _is_short_fact(sentence: str) -> bool:
    """A leading fact such as "3 years." or "Spain.", not a full clause."""
    words = _words(sentence)
    return 0 < len(words) <= _SHORT_FACT_WORDS and len(sentence) <= 80


def drop_cited_sentences(body: str, quote: str) -> str:
    """Drop sentences that repeat the source quote. The rest stays in full.

    The opening short fact stays even when it shares words with the quote.
    """
    text = (body or "").strip()
    if not text or not (quote or "").strip():
        return text
    opening = _SENTENCE_RE.split(text, maxsplit=1)[0].strip()
    keep_opening = _is_short_fact(opening)
    paragraphs: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        kept: list[str] = []
        for part in _SENTENCE_RE.split(paragraph):
            sentence = part.strip()
            if not sentence:
                continue
            if keep_opening and sentence == opening:
                kept.append(sentence)
                continue
            if repeats_cited_sentence(sentence, quote):
                continue
            kept.append(sentence)
        if kept:
            paragraphs.append(" ".join(kept))
    return "\n\n".join(paragraphs)


def _content_words(text: str) -> set[str]:
    return {
        word
        for word in _CONTENT_WORD_RE.findall((text or "").lower())
        if word not in _OVERLAP_STOPWORDS
    }


def _source_supports_answer(source: dict[str, object], answer: str) -> bool:
    """True when the answer cites this source or its quote overlaps the answer."""
    section = str(source.get("section") or "").strip()
    if section and re.search(rf"\bsection\s+{re.escape(section)}\b", answer, re.IGNORECASE):
        return True
    page = source.get("page")
    if page not in (None, "", "N/A") and re.search(rf"\bpage\s+{page}\b", answer, re.IGNORECASE):
        return True
    quote = str(source.get("preview") or "")
    shared = _content_words(quote) & _content_words(answer)
    if not shared:
        return False
    if len(_content_words(answer)) <= 6:
        return True
    if any(word.isdigit() for word in shared):
        return True
    return len(shared) >= 3


def sources_the_answer_uses(
    sources: list[dict[str, object]], answer: str
) -> list[dict[str, object]]:
    """Sources the answer cites or whose quote overlaps it.

    Story: a second page can be retrieved and still have nothing to do with
    the answer. The card should show the pages the answer uses.
    Steps: keep overlapping or cited sources. If that would leave none, keep
    the first source.
    """
    if not sources:
        return []
    kept = [source for source in sources if _source_supports_answer(source, answer)]
    return kept or sources[:1]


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
