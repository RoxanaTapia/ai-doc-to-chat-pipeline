from ai_doc.chunking.annotate import (
    annotate_chunk_sections,
    dominant_section_in_chunk,
    section_at_offset,
)
from ai_doc.chunking.chunk import Chunk
from ai_doc.chunking.header_split import split_documents_by_legal_headers
from ai_doc.chunking.headers import find_legal_headers, find_section_headers
from ai_doc.chunking.page_cap import limit_chunks_per_page
from ai_doc.retrieve.narrow import (
    _chunk_contains_section,
    _extract_section_text,
    _trim_document_to_section,
    chunk_on_section,
    extract_target_section,
    narrow_to_section,
)
from ai_doc.retrieve.rank import rank
from ai_doc.retrieve.results import (
    FirstStageResult,
    RankedPool,
    Retrieval,
    SearchIndexes,
)
from ai_doc.retrieve.settings import (
    DedupeSettings,
    NarrowSettings,
    RankSettings,
    RerankerSettings,
    SectionBoostSettings,
)

NDA_PAGE_1 = """\
WHEREAS, the parties wish to share information.

1. Definition of Confidential Information
Confidential Information means any information with commercial value.

2. Exclusions from Confidential Information
Confidential Information does not include public information.
"""

NDA_PAGE_2 = """\
3. Obligations of the Receiving Party
The Receiving Party shall hold all Confidential Information in strict confidence.

4. Duration of Confidentiality
Obligations continue for five years from disclosure.
"""

BOUNDARY_CHUNK = """\
(d) is approved in writing by the Disclosing Party.

3. Obligations of the Receiving Party
The Receiving Party shall hold all Confidential Information in strict confidence.
(a) first duty
(b) second duty
(c) third duty
(d) fourth duty

4. Duration of Confidentiality
Obligations continue for five years from disclosure.
"""

HERE_PAGE_1 = """\
Name: John Doe
Project: Pilot

Purpose.
"Purpose" as used in this Agreement shall mean any work carried out for HERE.

Confidentiality.
"Confidential Information" shall mean technical and non-technical information.
I agree not to disclose, publish, or reveal Confidential Information to any third party.
I agree not to make any public announcement of this NDA.
I agree to refrain from taking copies of Confidential Information.

No Further Rights.
Nothing herein shall grant any ownership of the Confidential Information.
"""

TOC_BLEED_PAGE = """\
CONFIDENTIALITY AND NON-DISCLOSURE AGREEMENT

TABLE OF CONTENTS
1. Definition of Confidential Information ............. 1
2. Exclusions from Confidential Information ........... 2
3. Obligations of the Receiving Party ................. 3

WHEREAS, the parties wish to share information.

1. Definition of Confidential Information
Confidential Information means any information with commercial value.

2. Exclusions from Confidential Information
Confidential Information does not include public information.

3. Obligations of the Receiving Party
The Receiving Party shall hold all Confidential Information in strict confidence.

Note for pilot testers:
1. How is Confidential Information defined in Section 1?
2. What obligations does Section 3 impose on the Receiving Party?
"""


def test_extract_target_section_parses_common_patterns() -> None:
    """Extract target section parses common patterns."""
    assert extract_target_section("What does Section 3 require?") == "3"
    assert extract_target_section("defined in section 1") == "1"
    assert extract_target_section("See § 7 for venue") == "7"
    assert extract_target_section("liquidated damages?") is None


def test_extract_target_section_infers_definition_walkthrough() -> None:
    """Extract target section infers definition walkthrough."""
    assert extract_target_section("What's confidential information?") == "1"
    assert extract_target_section("What is confidential information?") == "1"
    assert extract_target_section("How is Confidential Information defined?") == "1"
    assert extract_target_section("Who are the parties to this agreement?") is None
    assert extract_target_section("What obligations apply to confidentiality?") is None


def test_find_section_headers_on_numbered_clauses() -> None:
    """Find section headers on numbered clauses."""
    headers = find_section_headers(NDA_PAGE_1)
    assert [item[1] for item in headers] == ["1", "2"]
    assert "Definition" in headers[0][2]


def test_section_at_offset_follows_nearest_header() -> None:
    """Section at offset follows nearest header."""
    headers = find_section_headers(NDA_PAGE_1)
    preamble_section, _ = section_at_offset(headers, 0)
    assert preamble_section is None
    section_one, title = section_at_offset(headers, headers[0][0] + 5)
    assert section_one == "1"
    assert "Definition" in (title or "")


def test_annotate_chunk_sections_tags_sections() -> None:
    """Annotate chunk sections tags sections."""
    chunks = [
        Chunk(
            page_content="Confidential Information means any information with commercial value.",
            metadata={"page": 1, "start_index": 80},
        ),
        Chunk(
            page_content="3. Obligations of the Receiving Party\nHold in strict confidence.",
            metadata={"page": 2, "start_index": 0},
        ),
    ]
    annotate_chunk_sections(chunks, {1: NDA_PAGE_1, 2: NDA_PAGE_2})
    assert chunks[0].metadata.get("section") == "1"
    assert chunks[1].metadata.get("section") == "3"


def test_dominant_section_tags_boundary_chunk_as_section_three() -> None:
    """Dominant section tags boundary chunk as section three."""
    section, title = dominant_section_in_chunk(BOUNDARY_CHUNK)
    assert section == "3"
    assert "Obligations" in (title or "")

    chunks = [
        Chunk(
            page_content=BOUNDARY_CHUNK,
            metadata={"page": 2, "start_index": 120},
        ),
    ]
    annotate_chunk_sections(chunks, {2: NDA_PAGE_2})
    assert chunks[0].metadata.get("section") == "3"
    assert chunks[0].metadata.get("section_span") == "multi"


def test_extract_section_text_trims_at_next_header() -> None:
    """Extract section text trims at next header."""
    trimmed = _extract_section_text(BOUNDARY_CHUNK, "3")
    assert trimmed is not None
    assert trimmed.startswith("3. Obligations")
    assert "fourth duty" in trimmed
    assert "4. Duration" not in trimmed
    assert _chunk_contains_section(trimmed, "3")
    assert not _chunk_contains_section(trimmed, "4")


def _rank_settings(**overrides: object) -> RankSettings:
    top_k = int(overrides.pop("top_k", 3))
    if overrides:
        raise TypeError(f"unexpected rank overrides: {sorted(overrides)}")
    return RankSettings(
        top_k=top_k,
        max_chunks_per_page=0,
        dedupe=DedupeSettings(enabled=False, prefix_chars=180),
        section_boost=SectionBoostSettings(enabled=True, boost=1.5, min_chunks=2),
        reranker=RerankerSettings(enabled=False, model_name="unused", top_n=8),
    )


def _narrow_settings(*, hard_filter: bool = True, min_chunks: int = 2) -> NarrowSettings:
    return NarrowSettings(hard_filter=hard_filter, min_chunks=min_chunks)


def test_rank_prefers_matching_section() -> None:
    """Rank prefers matching section."""
    candidates = [
        (Chunk(page_content="2. Exclusions", metadata={"section": "2"}), 0.9),
        (Chunk(page_content="3. Obligations", metadata={"section": "3"}), 0.7),
        (Chunk(page_content="WHEREAS preamble", metadata={}), 0.85),
        (Chunk(page_content="4. Duration", metadata={"section": "4"}), 0.6),
        (Chunk(page_content="more sec 3", metadata={"section": "3"}), 0.55),
    ]
    ranked = rank(
        "What does Section 3 impose?",
        FirstStageResult(ranked=candidates, mode="semantic", warning=None, diag={}),
        reranker=None,
        settings=_rank_settings(top_k=3),
    )
    sections = [doc.metadata.get("section") for doc, _score in ranked.chunks]
    assert sections.count("3") >= 2
    assert ranked.warning is None


def test_rank_keeps_order_without_section_in_query() -> None:
    """Rank keeps order without section in query."""
    candidates = [
        (Chunk(page_content="a", metadata={"section": "1"}), 0.5),
        (Chunk(page_content="b", metadata={"section": "2"}), 0.9),
    ]
    ranked = rank(
        "liquidated damages?",
        FirstStageResult(ranked=candidates, mode="semantic", warning=None, diag={}),
        reranker=None,
        settings=_rank_settings(top_k=2),
    )
    assert ranked.warning is None
    assert [doc.page_content for doc, _score in ranked.chunks] == ["a", "b"]


def test_hard_context_filter_keeps_only_target_section() -> None:
    """Hard context filter keeps only target section."""
    ranked = [
        (Chunk(page_content="2. Exclusions", metadata={"section": "2"}), 1.0),
        (Chunk(page_content="3. Obligations", metadata={"section": "3"}), 0.8),
        (Chunk(page_content="WHEREAS preamble", metadata={}), 0.7),
    ]
    corpus = ranked[1:] + [
        (
            Chunk(
                page_content="3. Obligations\nAdditional duty text from corpus.",
                metadata={"section": "3"},
            ),
            0.0,
        ),
    ]
    corpus_docs = [doc for doc, _ in corpus]

    progress, filtered = narrow_to_section(
        "What does Section 3 require?",
        Retrieval(),
        RankedPool(chunks=ranked, mode="semantic", warning=None, rerank_ms=0.0),
        indexes=SearchIndexes(faiss=object(), bm25=None, bm25_warning=None, chunks=corpus_docs),
        settings=_narrow_settings(hard_filter=True, min_chunks=2),
        top_k=5,
    )
    sections = {doc.metadata.get("section") for doc, _ in filtered}
    assert sections == {"3"}
    assert len(filtered) >= 2
    assert progress.warning is None


def test_hard_context_filter_rejects_mis_tagged_section_four_content() -> None:
    """Hard context filter rejects mis tagged section four content."""
    mis_tagged = Chunk(
        page_content=(
            "continuing obligations from prior text.\n"
            "4. Duration of Confidentiality\n"
            "Obligations continue for five years from disclosure."
        ),
        metadata={"section": "3"},
    )
    valid = Chunk(
        page_content="3. Obligations of the Receiving Party\nHold in strict confidence.",
        metadata={"section": "3"},
    )
    ranked = [(mis_tagged, 1.0), (valid, 0.9)]

    _progress, filtered = narrow_to_section(
        "What does Section 3 require?",
        Retrieval(),
        RankedPool(chunks=ranked, mode="semantic", warning=None, rerank_ms=0.0),
        indexes=SearchIndexes(faiss=object(), bm25=None, bm25_warning=None, chunks=[valid]),
        settings=_narrow_settings(hard_filter=True, min_chunks=1),
        top_k=5,
    )
    assert len(filtered) == 1
    assert "4. Duration" not in filtered[0][0].page_content
    assert filtered[0][0].page_content.startswith("3.")


def test_hard_context_filter_trims_multi_section_chunks() -> None:
    """Hard context filter trims multi section chunks."""
    ranked = [(Chunk(page_content=BOUNDARY_CHUNK, metadata={"section": "3"}), 1.0)]
    progress, filtered = narrow_to_section(
        "What does Section 3 require?",
        Retrieval(),
        RankedPool(chunks=ranked, mode="semantic", warning=None, rerank_ms=0.0),
        indexes=SearchIndexes(faiss=object(), bm25=None, bm25_warning=None, chunks=[]),
        settings=_narrow_settings(hard_filter=True, min_chunks=1),
        top_k=5,
    )
    assert progress.warning is None
    assert len(filtered) == 1
    content = filtered[0][0].page_content
    assert content.startswith("3.")
    assert "4. Duration" not in content


def test_hard_context_filter_skipped_when_no_section_in_query() -> None:
    """Hard context filter skipped when no section in query."""
    ranked = [
        (Chunk(page_content="damages", metadata={"section": "6"}), 1.0),
    ]
    progress, filtered = narrow_to_section(
        "liquidated damages?",
        Retrieval(),
        RankedPool(chunks=ranked, mode="semantic", warning=None, rerank_ms=0.0),
        indexes=SearchIndexes(faiss=object(), bm25=None, bm25_warning=None, chunks=[]),
        settings=_narrow_settings(hard_filter=True, min_chunks=2),
        top_k=5,
    )
    assert filtered == ranked
    assert progress.warning is None


def test_chunk_on_section_uses_content_not_metadata_alone() -> None:
    """Chunk on section uses content not metadata alone."""
    mis_tagged = Chunk(
        page_content="4. Duration of Confidentiality\nFive years.",
        metadata={"section": "3"},
    )
    assert chunk_on_section(mis_tagged, "3") is False
    assert chunk_on_section(
        Chunk(page_content="3. Obligations\nDuty text.", metadata={}),
        "3",
    )


def test_limit_chunks_per_page_caps_same_page_results() -> None:
    """Limit chunks per page caps same page results."""
    candidates = [
        (Chunk(page_content="a", metadata={"page": 1}), 1.0),
        (Chunk(page_content="b", metadata={"page": 1}), 0.9),
        (Chunk(page_content="c", metadata={"page": 2}), 0.8),
        (Chunk(page_content="d", metadata={"page": 1}), 0.7),
        (Chunk(page_content="e", metadata={"page": 3}), 0.6),
    ]
    limited = limit_chunks_per_page(candidates, top_k=5, max_per_page=2)
    pages = [doc.metadata["page"] for doc, _ in limited]
    assert pages.count(1) == 2
    assert len(limited) == 4


def test_trim_document_to_section_returns_copy() -> None:
    """Trim document to section returns copy."""
    doc = Chunk(page_content=BOUNDARY_CHUNK, metadata={"page": 2, "section": "3"})
    trimmed = _trim_document_to_section(doc, "3")
    assert trimmed is not None
    assert trimmed.page_content != doc.page_content
    assert trimmed.metadata["section"] == "3"


def test_find_legal_headers_on_title_style_clauses() -> None:
    """Find legal headers on title style clauses."""
    headers = find_legal_headers(HERE_PAGE_1)
    titles = [item[2] for item in headers]
    assert "Purpose" in titles
    assert "Confidentiality" in titles
    assert "No Further Rights" in titles


def test_split_documents_by_legal_headers_isolates_confidentiality() -> None:
    """Split documents by legal headers isolates confidentiality."""
    page_docs = [Chunk(page_content=HERE_PAGE_1, metadata={"page": 1})]
    sections = split_documents_by_legal_headers(page_docs)
    confidentiality = [
        doc for doc in sections if doc.metadata.get("section_title") == "Confidentiality"
    ]
    assert len(confidentiality) == 1
    text = confidentiality[0].page_content
    assert text.startswith("Confidentiality.")
    assert "agree not to disclose" in text
    assert "agree not to make any public announcement" in text
    assert "No Further Rights" not in text


def test_chunk_contains_section_matches_title_slug() -> None:
    """Chunk contains section matches title slug."""
    doc = Chunk(
        page_content="Confidentiality.\nI agree not to disclose information.",
        metadata={"section": "confidentiality", "section_title": "Confidentiality"},
    )
    assert _chunk_contains_section(doc.page_content, "confidentiality")
    assert doc.metadata.get("section") == "confidentiality"


def test_find_legal_headers_skips_toc_and_faq_lines() -> None:
    """Find legal headers skips toc and faq lines."""
    headers = find_legal_headers(TOC_BLEED_PAGE)
    ids = [item[1] for item in headers]
    titles = [item[2] for item in headers]
    assert ids == ["1", "2", "3"]
    assert all("...." not in title for title in titles)
    assert all("How is" not in title for title in titles)
    assert all(title for title in titles)  # real clauses keep titles


def test_split_documents_keeps_toc_out_of_section_bodies() -> None:
    """Split documents keeps toc out of section bodies."""
    sections = split_documents_by_legal_headers(
        [Chunk(page_content=TOC_BLEED_PAGE, metadata={"page": 1})]
    )
    by_section = {
        doc.metadata.get("section"): doc for doc in sections if doc.metadata.get("section")
    }
    preamble = next(doc for doc in sections if doc.metadata.get("section_title") == "preamble")
    notes = next(
        (doc for doc in sections if doc.metadata.get("section_title") == "notes"),
        None,
    )

    assert "TABLE OF CONTENTS" in preamble.page_content
    assert "............." in preamble.page_content
    assert "WHEREAS" in preamble.page_content
    assert "means any information" not in preamble.page_content

    section_one = by_section["1"]
    assert section_one.page_content.startswith("1. Definition")
    assert "means any information" in section_one.page_content
    assert "............." not in section_one.page_content
    assert "WHEREAS" not in section_one.page_content
    assert "How is" not in section_one.page_content

    section_three = by_section["3"]
    assert "strict confidence" in section_three.page_content
    assert "How is" not in section_three.page_content
    assert "Note for pilot" not in section_three.page_content

    assert notes is not None
    assert "How is Confidential Information defined" in notes.page_content


def test_split_documents_preamble_isolated_from_section_one() -> None:
    """Split documents preamble isolated from section one."""
    page = """\
Parties agree as follows.

1. Definition of Confidential Information
Confidential Information means trade secrets.
"""
    sections = split_documents_by_legal_headers([Chunk(page_content=page, metadata={"page": 1})])
    assert sections[0].metadata.get("section_title") == "preamble"
    assert "Parties agree" in sections[0].page_content
    assert sections[1].metadata.get("section") == "1"
    assert sections[1].page_content.startswith("1. Definition")
    assert "Parties agree" not in sections[1].page_content
