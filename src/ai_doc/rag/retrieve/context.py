"""Build the context string and drop near-duplicate chunks."""

from __future__ import annotations

from ai_doc.rag.chunking.chunk import Chunk


def _normalize_snippet(text: str, prefix_chars: int) -> str:
    return " ".join((text or "").split())[:prefix_chars].lower()


def _is_near_duplicate(snippet: str, seen: list[str]) -> bool:
    if not snippet:
        return True
    for prev in seen:
        if snippet == prev:
            return True
        if len(snippet) > 40 and len(prev) > 40 and (snippet in prev or prev in snippet):
            return True
    return False


def dedupe_similar_chunks(
    candidates: list[tuple[Chunk, float]],
    *,
    top_k: int,
    prefix_chars: int = 180,
    min_tiny_chars: int = 40,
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
        if len(text) < min_tiny_chars and page_max_lens.get(page, 0) > len(text) * 2:
            continue

        seen_snippets.append(snippet)
        final.append((doc, score))
        if len(final) >= top_k:
            break

    return final


def assemble_context(
    raw_results: list[tuple[Chunk, float]],
    *,
    use_page_separators: bool,
) -> str:
    """Build the exact context string that is fed to the generator."""
    if use_page_separators:
        chunks_with_pages = []
        for doc, _score in raw_results:
            page = doc.metadata.get("page", "?")
            chunks_with_pages.append(f"─── Page {page} ───\nPage {page}: {doc.page_content}")
        return "\n".join(chunks_with_pages)
    return "\n\n".join(doc.page_content for doc, _score in raw_results)
