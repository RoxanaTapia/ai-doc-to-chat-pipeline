"""Sort source cards, drop weak overlap, and build the source payload."""

from __future__ import annotations

from ai_doc.chunking.chunk import Chunk
from ai_doc.generate.checks import (
    OVERLAP_STOPWORDS,
    TOKEN_RE,
    is_insufficient_answer,
)

# Default Jaccard floor for Sources answer-overlap (#82). Modest because
# answers are short relative to chunks; tune upward if citations stay noisy.
DEFAULT_ANSWER_OVERLAP_MIN_SCORE = 0.08


def _similarity_score(doc: Chunk) -> float:
    """UI similarity from metadata; missing/non-numeric → lowest."""
    score = doc.metadata.get("similarity")
    if isinstance(score, (int, float)):
        return float(score)
    return float("-inf")


def sort_source_docs(
    docs: list[Chunk],
    *,
    target_section: str | None,
) -> list[Chunk]:
    """
    Order Sources for display: on-section first, then similarity descending.

    When ``target_section`` is set, section-matched chunks rank above off-section
    ones; within each group, higher ``metadata["similarity"]`` wins. With no
    target section, order by similarity only. Missing scores sort last.
    """
    if not docs:
        return []

    if not target_section:
        return sorted(docs, key=_similarity_score, reverse=True)

    from ai_doc.retrieve.section_match import chunk_on_section

    return sorted(
        docs,
        key=lambda doc: (chunk_on_section(doc, target_section), _similarity_score(doc)),
        reverse=True,
    )


def _content_tokens(text: str) -> set[str]:
    """Lowercase alnum tokens minus a light stopword list."""
    return {tok for tok in TOKEN_RE.findall((text or "").lower()) if tok not in OVERLAP_STOPWORDS}


def token_overlap_score(answer: str, chunk_text: str) -> float:
    """
    Deterministic token Jaccard between answer and chunk (0.0–1.0).

    Empty answer or empty chunk → 0.0. No LLM calls.
    """
    answer_tokens = _content_tokens(answer)
    chunk_tokens = _content_tokens(chunk_text)
    if not answer_tokens or not chunk_tokens:
        return 0.0

    intersection = answer_tokens & chunk_tokens
    union = answer_tokens | chunk_tokens
    return len(intersection) / len(union)


def _answer_digit_tokens(answer: str) -> set[str]:
    """Digit tokens in the answer (e.g. ``3`` from '3 years')."""
    return {tok for tok in _content_tokens(answer) if tok.isdigit()}


def _chunk_contains_answer_digits(chunk_text: str, digits: set[str]) -> bool:
    """True when every answer digit appears in the chunk text."""
    if not digits:
        return True
    text = chunk_text or ""
    return all(digit in text for digit in digits)


def _chunk_supports_answer_tokens(chunk_text: str, answer: str) -> bool:
    """True when the chunk carries the answer's numbers and at least one other token."""
    answer_tokens = _content_tokens(answer)
    if not answer_tokens:
        return False
    chunk_tokens = _content_tokens(chunk_text)
    digits = {tok for tok in answer_tokens if tok.isdigit()}
    words = answer_tokens - digits
    if digits and not _chunk_contains_answer_digits(chunk_text, digits):
        return False
    if words:
        return bool(words & chunk_tokens)
    return bool(digits) and digits <= chunk_tokens


def filter_docs_overlapping_answer(
    docs: list[Chunk],
    answer: str,
    *,
    min_score: float = DEFAULT_ANSWER_OVERLAP_MIN_SCORE,
) -> list[Chunk]:
    """
    Keep Sources chunks that support ``answer``, in the given retrieval order.

    Prefer Jaccard overlap at ``min_score``. Short answers like "3 years" often
    miss that floor, so fall back to chunks that contain the answer's numbers
    and at least one other content token. If nothing supports the answer, keep
    only the first retrieved chunk, not the whole unfiltered list.
    """
    if not docs or not (answer or "").strip():
        return docs

    digits = _answer_digit_tokens(answer)
    scored_hits = [
        doc for doc in docs if token_overlap_score(answer, doc.page_content or "") >= min_score
    ]
    if digits:
        numbered = [
            doc
            for doc in scored_hits
            if _chunk_contains_answer_digits(doc.page_content or "", digits)
        ]
        scored_hits = numbered
    if scored_hits:
        return scored_hits

    token_hits = [
        doc for doc in docs if _chunk_supports_answer_tokens(doc.page_content or "", answer)
    ]
    if token_hits:
        return token_hits
    return docs[:1]


def readable_excerpt(text: str, max_chars: int) -> str:
    """Trim chunk text at word or sentence boundaries for source previews."""
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    snippet = cleaned[:max_chars]
    for sep in (". ", "; ", ", ", " "):
        cut = snippet.rfind(sep)
        if cut > max_chars // 2:
            return f"{snippet[: cut + len(sep)].strip()}…"
    return f"{snippet.rstrip()}…"


def build_sources_payload(
    retrieved_docs: list[Chunk],
    *,
    query: str | None = None,
    answer: str | None = None,
    display_max: int,
    preview_chars: int,
    checklist_preview_chars: int = 80,
) -> list[dict]:
    """Create a compact serializable source payload per assistant answer."""
    from ai_doc.retrieve.query_section import extract_target_section
    from ai_doc.retrieve.section_match import chunk_on_section

    if is_insufficient_answer(answer or "", query):
        return []

    target_section = extract_target_section(query) if query else None
    # Keep retrieval/ranked order. Do not re-sort by page or raw similarity.
    ordered = list(retrieved_docs)
    if answer:
        ordered = filter_docs_overlapping_answer(ordered, answer)
    if target_section:
        on_section = [doc for doc in ordered if chunk_on_section(doc, target_section)]
        if on_section:
            ordered = on_section
    payload = []
    for chunk in ordered[:display_max]:
        similarity = chunk.metadata.get("similarity")
        entry = {
            "page": chunk.metadata.get("page", "N/A"),
            "score": round(similarity, 3) if isinstance(similarity, (float, int)) else "N/A",
            "preview": readable_excerpt(chunk.page_content, preview_chars),
        }
        section = chunk.metadata.get("section")
        section_title = chunk.metadata.get("section_title")
        if section not in (None, ""):
            entry["section"] = str(section)
        if isinstance(section_title, str) and section_title.strip():
            entry["section_title"] = section_title.strip()
        if target_section is not None:
            entry["checklist_preview"] = readable_excerpt(
                chunk.page_content,
                checklist_preview_chars,
            )
            entry["on_section"] = chunk_on_section(chunk, target_section)
        payload.append(entry)
    return payload
