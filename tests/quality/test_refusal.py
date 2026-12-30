"""Sample NDA penalty question must take the sentinel refusal path."""

from __future__ import annotations

from paths import repo_root

from ai_doc.rag.answer.checks import (
    INSUFFICIENT_CONTEXT_ANSWER,
    context_sufficient_for_query,
    is_insufficient_answer,
    visitor_refusal_answer,
)
from ai_doc.rag.answer.sources import (
    build_sources_payload,
)
from ai_doc.rag.chunking.chunk import Chunk
from ai_doc.rag.chunking.sections import chunk_pages
from ai_doc.rag.config import load_rag_prompt
from ai_doc.rag.index.bm25 import build_bm25_index, tokenize_for_bm25
from ai_doc.rag.ingest.pages import extract_pdf
from ai_doc.rag.retrieve.clauses import prefer_clause_chunks
from ai_doc.rag.retrieve.context import (
    assemble_context,
)

PROJECT_ROOT = repo_root()

PENALTY_QUESTION = "What is the penalty fee if Beta Labs breaks this agreement?"
TERM_QUESTION = "How long does this agreement last?"
NEAR_MISS = "no fee is specified; Section 6 allows injunctive relief"
TERM_WITH_UNSPECIFIED = (
    "The agreement lasts 3 years from the date of signing. The exact signing date is not specified."
)
SAMPLE_NDA = PROJECT_ROOT / "docs" / "product" / "sample-nda.pdf"


def _retrieve_sample_nda(query: str, *, top_k: int = 5) -> list[Chunk]:
    extracted = extract_pdf(SAMPLE_NDA, enable_ocr=False)
    chunks = chunk_pages(
        extracted.page_docs,
        chunk_size=1000,
        chunk_overlap=200,
        split_on_legal_headers=True,
    )
    bm25, warning = build_bm25_index(chunks)
    assert bm25 is not None, warning
    tokens = tokenize_for_bm25(query)
    scores = bm25.get_scores(tokens)
    ranked = sorted(zip(chunks, scores, strict=True), key=lambda item: item[1], reverse=True)
    return [doc for doc, score in ranked[:top_k] if score > 0]


def _stub_generator(_context: str, _query: str) -> str:
    return INSUFFICIENT_CONTEXT_ANSWER


def test_prompt_forbids_a_guess_when_the_penalty_is_missing() -> None:
    """Prompt forbids a guess when the penalty is missing."""
    # Given the prompt the hosted model follows.
    # When the question is about a penalty the file does not state.
    # Then the prompt requires the refusal sentence and forbids a nearby guess.
    template = load_rag_prompt()
    assert INSUFFICIENT_CONTEXT_ANSWER in template
    assert "Do not give partial or adjacent answers" in template
    assert NEAR_MISS in template
    assert "Use the exact sentinel sentence instead" in template


def test_answer_uses_the_refusal_sentence_when_the_penalty_is_missing() -> None:
    """Answer uses the refusal sentence when the penalty is missing."""
    # Given nearby passages from the sample NDA.
    # When the model returns the refusal sentence for the penalty question.
    # Then the page shows no sources.
    retrieved = _retrieve_sample_nda(PENALTY_QUESTION)
    assert retrieved, "retrieval should still return nearby passages from the NDA"
    context = assemble_context(
        [(doc, float(idx)) for idx, doc in enumerate(retrieved, start=1)],
        use_page_separators=True,
    )
    answer = _stub_generator(context, PENALTY_QUESTION)

    assert answer == INSUFFICIENT_CONTEXT_ANSWER
    assert is_insufficient_answer(answer)
    assert is_insufficient_answer(NEAR_MISS, PENALTY_QUESTION)
    assert not is_insufficient_answer(NEAR_MISS, TERM_QUESTION)
    assert (
        build_sources_payload(
            retrieved,
            query=PENALTY_QUESTION,
            answer=answer,
            display_max=3,
            preview_chars=280,
        )
        == []
    )


def test_answer_refuses_when_the_penalty_fee_is_not_in_the_document() -> None:
    """Answer refuses when the penalty fee is not in the document."""
    # Given the sample NDA has no penalty fee.
    # When the model guesses, refuses, or quotes a nearby clause.
    # Then the visitor sees the refusal sentence and no sources.
    retrieved = _retrieve_sample_nda(PENALTY_QUESTION)
    assert retrieved, "retrieval should still return nearby passages from the NDA"
    context = assemble_context(
        [(doc, float(idx)) for idx, doc in enumerate(retrieved, start=1)],
        use_page_separators=True,
    )
    sufficient, gap = context_sufficient_for_query(PENALTY_QUESTION, context)
    assert not sufficient
    assert gap == "amount_missing"

    stubs = (
        INSUFFICIENT_CONTEXT_ANSWER,
        "This isn\u2019t in the document, so I won\u2019t guess. Ask about something it covers.",
        "No penalty fee is specified; Section 6 allows injunctive relief",
    )
    for stub in stubs:
        answer = visitor_refusal_answer(stub, PENALTY_QUESTION)
        assert answer == INSUFFICIENT_CONTEXT_ANSWER
        assert (
            build_sources_payload(
                retrieved,
                query=PENALTY_QUESTION,
                answer=stub,
                display_max=3,
                preview_chars=280,
            )
            == []
        )


def test_sources_stay_on_page_two_when_the_term_answer_ends_with_unspecified() -> None:
    """Sources stay on page two when the term answer ends with unspecified."""
    # Given the term clause is on page 2 of the sample NDA.
    # When the answer states the term and then says a date is not specified.
    # Then the source stays on that clause.
    retrieved = _retrieve_sample_nda(TERM_QUESTION)
    assert retrieved, "retrieval should return the term clause from the NDA"
    assert not is_insufficient_answer(TERM_WITH_UNSPECIFIED)
    assert not is_insufficient_answer(TERM_WITH_UNSPECIFIED, TERM_QUESTION)
    assert visitor_refusal_answer(TERM_WITH_UNSPECIFIED, TERM_QUESTION) == TERM_WITH_UNSPECIFIED
    payload = build_sources_payload(
        retrieved,
        query=TERM_QUESTION,
        answer=TERM_WITH_UNSPECIFIED,
        display_max=3,
        preview_chars=280,
    )
    assert payload
    assert str(payload[0].get("page")) == "2"
    assert "three (3) years" in (payload[0].get("preview") or "")
    joined = " ".join(entry.get("preview") or "" for entry in payload)
    assert "Entire Agreement" not in joined
    assert "Governing Law" not in joined


def test_answer_cites_page_one_when_the_question_asks_who_the_parties_are() -> None:
    """Answer cites page one when the question asks who the parties are."""
    # Given section 8 mentions "the parties" and the names are on page 1.
    # When the question asks who the parties are.
    # Then the source is page 1, not section 8.
    extracted = extract_pdf(SAMPLE_NDA, enable_ocr=False)
    chunks = chunk_pages(
        extracted.page_docs,
        chunk_size=1000,
        chunk_overlap=200,
        split_on_legal_headers=True,
    )
    entire = next(doc for doc in chunks if "Entire Agreement" in (doc.page_content or ""))
    ranked = [(entire, 0.95)] + [(doc, 0.1) for doc in chunks if doc is not entire]
    lifted = prefer_clause_chunks("Who are the parties?", ranked, chunks)
    assert int(lifted[0][0].metadata.get("page")) == 1
    assert "Acme Corp" in (lifted[0][0].page_content or "")
    assert "Entire Agreement" not in (lifted[0][0].page_content or "")
    payload = build_sources_payload(
        [doc for doc, _score in lifted],
        query="Who are the parties?",
        answer="Acme Corp is the disclosing party and Beta Labs Ltd is the receiving party.",
        display_max=3,
        preview_chars=280,
    )
    assert payload
    assert int(payload[0]["page"]) == 1
    assert payload[0].get("section") not in {"8", 8}
