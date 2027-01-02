"""Build the context string and drop near-duplicate chunks.

Story: the kept chunks become one context string the model reads.
Steps: assemble the context, then attach ranking and docs to the retrieval record.
Downstream: generate answers from ``Retrieval.context``.
"""

from __future__ import annotations

from dataclasses import replace

from ai_doc.chunking.chunk import Chunk
from ai_doc.retrieve.results import Ranked, RankedPool, Retrieval, RetrieveOptions

# Snippets longer than this may count as near-duplicates of a containing snippet.
_NEAR_DUPLICATE_MIN_CHARS = 40
# Default prefix used when the caller does not pass a config value.
_DEFAULT_DEDUPE_PREFIX_CHARS = 180
# A short chunk on a page that also has a much longer chunk is treated as boilerplate.
_TINY_CHUNK_RATIO = 2
_UNKNOWN_PAGE = "?"


def _normalize_snippet(text: str, prefix_chars: int) -> str:
    return " ".join((text or "").split())[:prefix_chars].lower()


def _is_near_duplicate(snippet: str, seen: list[str]) -> bool:
    if not snippet:
        return True
    for prev in seen:
        if snippet == prev:
            return True
        if (
            len(snippet) > _NEAR_DUPLICATE_MIN_CHARS
            and len(prev) > _NEAR_DUPLICATE_MIN_CHARS
            and (snippet in prev or prev in snippet)
        ):
            return True
    return False


def _dedupe_similar_chunks(
    candidates: list[tuple[Chunk, float]],
    *,
    top_k: int,
    prefix_chars: int = _DEFAULT_DEDUPE_PREFIX_CHARS,
    min_tiny_chars: int = _NEAR_DUPLICATE_MIN_CHARS,
) -> list[tuple[Chunk, float]]:
    """Drop near-duplicate chunks (same page, overlapping prefix, or tiny boilerplate)."""
    if not candidates:
        return []

    page_max_lens: dict[object, int] = {}
    for doc, _score in candidates:
        page = doc.metadata.get("page")
        length = len((doc.page_content or "").strip())
        page_max_lens[page] = max(page_max_lens.get(page, 0), length)

    final: list[tuple[Chunk, float]] = []
    seen_snippets: list[str] = []

    for doc, score in candidates:
        text = (doc.page_content or "").strip()
        snippet = _normalize_snippet(text, prefix_chars)
        if _is_near_duplicate(snippet, seen_snippets):
            continue

        page = doc.metadata.get("page")
        too_short = len(text) < min_tiny_chars
        longer_on_page = page_max_lens.get(page, 0) > len(text) * _TINY_CHUNK_RATIO
        if too_short and longer_on_page:
            continue

        seen_snippets.append(snippet)
        final.append((doc, score))
        if len(final) >= top_k:
            break

    return final


def _assemble_context(
    raw_results: list[tuple[Chunk, float]],
    *,
    use_page_separators: bool,
) -> str:
    """Build the exact context string that is fed to the generator."""
    if use_page_separators:
        chunks_with_pages = []
        for doc, _score in raw_results:
            page = doc.metadata.get("page", _UNKNOWN_PAGE)
            chunks_with_pages.append(f"─── Page {page} ───\nPage {page}: {doc.page_content}")
        return "\n".join(chunks_with_pages)
    return "\n\n".join(doc.page_content for doc, _score in raw_results)


def build_context(
    progress: Retrieval,
    ranked: RankedPool,
    section_chunks: Ranked,
    *,
    options: RetrieveOptions,
) -> Retrieval:
    """Attach the pre-filter ranking and the model context string.

    Story: the kept chunks become one context string the model reads.
    Steps: assemble the context, then attach ranking and docs to the retrieval record.
    Downstream: generate answers from ``context``; the demo shows ``raw_results``.
    """
    # Step 1: assemble the model context from the kept chunks.
    context = _assemble_context(section_chunks, use_page_separators=options.use_page_separators)
    # Step 2: attach the pre-filter ranking and the kept docs.
    return replace(
        progress,
        raw_results=ranked.chunks,
        retrieved_docs=[doc for doc, _score in section_chunks],
        context=context,
    )
