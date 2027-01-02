"""Verify 10-PDF and 20-PDF English text corpora ingest, retrieve, and refuse.

The synthetic files are built in tmp_path. Ingest, chunk, index, retrieve, and
the dummy answer writer stay on the existing ai_doc APIs. Retrieval internals
are not changed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from ai_doc.chunking.chunk import Chunk
from ai_doc.chunking.sections import chunk_pages
from ai_doc.generate.checks import INSUFFICIENT_CONTEXT_ANSWER, context_sufficient_for_query
from ai_doc.generate.sources import build_sources_payload
from ai_doc.generate.write_answer import _generate_answer
from ai_doc.index.bm25 import build_bm25_index
from ai_doc.index.sample import build_faiss_index, index_settings
from ai_doc.ingest.pages import extract_pdf, page_text_counts
from ai_doc.retrieval_settings import load_retrieval_settings
from ai_doc.retrieve import RetrieveOptions, SearchIndexes
from ai_doc.retrieve.retrieve import run_pipeline
from ai_doc.yaml_config import load_yaml_config

OUT_OF_SCOPE_QUESTION = "What is the penalty fee if the vendor misses a shipment?"


@dataclass(frozen=True)
class TargetClause:
    """One fact that lives on a named PDF and page."""

    source: str
    page: int
    token: str
    sentence: str
    question: str


@dataclass(frozen=True)
class CorpusSpec:
    """Page counts and the clauses the questions should find."""

    name: str
    page_counts: tuple[int, ...]
    targets: tuple[TargetClause, ...]

    @property
    def pdf_count(self) -> int:
        return len(self.page_counts)

    @property
    def page_total(self) -> int:
        return sum(self.page_counts)


@dataclass(frozen=True)
class IndexedCorpus:
    """Chunks and search indexes built from one PDF batch."""

    chunks: list[Chunk]
    indexes: SearchIndexes
    pdf_count: int
    page_total: int
    ingest_s: float
    index_s: float


def _pdf_name(index: int) -> str:
    return f"corpus-{index:02d}.pdf"


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_text_pdf(path: Path, pages: list[str]) -> None:
    """Write a small English text PDF with one Helvetica line block per page."""
    if not pages:
        raise ValueError("a PDF needs at least one page")

    objects: list[bytes] = []

    def add(payload: str) -> int:
        objects.append(payload.encode("latin-1"))
        return len(objects)

    add("<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{3 + i * 2} 0 R" for i in range(len(pages)))
    add(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    font_id = 3 + len(pages) * 2
    for index, text in enumerate(pages):
        page_id = 3 + index * 2
        content_id = page_id + 1
        lines = [line for line in text.splitlines() if line.strip()] or [" "]
        drawn = ["BT", "/F1 11 Tf", "50 760 Td"]
        for line_no, line in enumerate(lines):
            if line_no:
                drawn.append("0 -14 Td")
            drawn.append(f"({_escape_pdf_text(line)}) Tj")
        drawn.append("ET")
        stream = "\n".join(drawn).encode("latin-1")
        add(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_id} 0 R /Resources << /Font << /F1 {font_id} 0 R >> >> >>"
        )
        add(f"<< /Length {len(stream)} >>\nstream\n{stream.decode('latin-1')}\nendstream")
    add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    offsets = [0]
    body = bytearray(b"%PDF-1.4\n")
    for number, payload in enumerate(objects, start=1):
        offsets.append(len(body))
        body.extend(f"{number} 0 obj\n".encode("ascii"))
        body.extend(payload)
        body.extend(b"\nendobj\n")
    xref_at = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    body.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        body.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    body.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n"
        ).encode("ascii")
    )
    path.write_bytes(bytes(body))


def _filler_page(source: str, page: int) -> str:
    return (
        f"{source} page {page} is ordinary operations text for the synthetic corpus.\n"
        f"This page records routine notes for document {source} and does not name a fee."
    )


def _corpus_10() -> CorpusSpec:
    targets = (
        TargetClause(
            source=_pdf_name(1),
            page=3,
            token="QX7WAREHOUSE",
            sentence="The bonded warehouse code for the north depot is QX7WAREHOUSE.",
            question="What is the bonded warehouse code QX7WAREHOUSE?",
        ),
        TargetClause(
            source=_pdf_name(4),
            page=8,
            token="K2INSPECT",
            sentence="Inspectors must run the K2INSPECT check every 14 days.",
            question="How often must inspectors run the K2INSPECT check?",
        ),
        TargetClause(
            source=_pdf_name(7),
            page=12,
            token="RIVERPORT",
            sentence="Finished goods leave the plant through the RIVERPORT gate.",
            question="Which gate do finished goods use, RIVERPORT or another?",
        ),
        TargetClause(
            source=_pdf_name(10),
            page=5,
            token="NINEYEARHOLD",
            sentence="Signed batch records stay on file for NINEYEARHOLD years.",
            question="How long do signed batch records stay on file under NINEYEARHOLD?",
        ),
    )
    return CorpusSpec(name="10-pdf", page_counts=(40,) * 10, targets=targets)


def _corpus_20() -> CorpusSpec:
    targets = (
        TargetClause(
            source=_pdf_name(2),
            page=4,
            token="M4COLDROOM",
            sentence="The backup cold room setpoint is M4COLDROOM degrees.",
            question="What is the backup cold room setpoint M4COLDROOM?",
        ),
        TargetClause(
            source=_pdf_name(9),
            page=11,
            token="ZULUROUTE",
            sentence="Night shipments follow the ZULUROUTE corridor after 21:00.",
            question="Which corridor do night shipments follow on ZULUROUTE?",
        ),
        TargetClause(
            source=_pdf_name(15),
            page=6,
            token="PALLETLYNX",
            sentence="Export pallets must carry the PALLETLYNX stamp before loading.",
            question="Which stamp must export pallets carry, PALLETLYNX?",
        ),
        TargetClause(
            source=_pdf_name(20),
            page=9,
            token="HARBORLAMP",
            sentence="The quay light test uses the HARBORLAMP checklist each Monday.",
            question="Which checklist does the quay light test use, HARBORLAMP?",
        ),
    )
    # 10 files of 38 pages and 10 files of 37 pages make 750 pages.
    page_counts = tuple(38 if index < 10 else 37 for index in range(20))
    return CorpusSpec(name="20-pdf", page_counts=page_counts, targets=targets)


def build_corpus(root: Path, spec: CorpusSpec) -> list[Path]:
    """Write the synthetic PDFs for one corpus spec."""
    by_source_page = {(item.source, item.page): item for item in spec.targets}
    paths: list[Path] = []
    for index, page_count in enumerate(spec.page_counts, start=1):
        source = _pdf_name(index)
        pages: list[str] = []
        for page in range(1, page_count + 1):
            target = by_source_page.get((source, page))
            if target is None:
                pages.append(_filler_page(source, page))
            else:
                pages.append(f"{target.sentence}\n{_filler_page(source, page)}")
        path = root / source
        write_text_pdf(path, pages)
        paths.append(path)
    return paths


def format_citation(chunk: Chunk) -> str:
    """Citation text: source PDF name and page number."""
    source = str(chunk.metadata.get("source") or "unknown")
    page = chunk.metadata.get("page", "N/A")
    return f"{source}, page {page}"


def ingest_and_index(paths: list[Path]) -> IndexedCorpus:
    """Read every PDF, chunk each file, then build FAISS and BM25."""
    model_name, chunk_size, chunk_overlap, header_split = index_settings()
    ingest_started = time.perf_counter()
    chunks: list[Chunk] = []
    page_total = 0
    for path in paths:
        extracted = extract_pdf(path, enable_ocr=False)
        text_pages, blank_pages = page_text_counts(extracted.page_docs)
        assert text_pages == len(extracted.page_docs), path.name
        assert blank_pages == 0, path.name
        page_total += len(extracted.page_docs)
        file_chunks = chunk_pages(
            extracted.page_docs,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            split_on_legal_headers=header_split,
        )
        for chunk in file_chunks:
            chunk.metadata["source"] = path.name
        chunks.extend(file_chunks)
    ingest_s = time.perf_counter() - ingest_started

    index_started = time.perf_counter()
    vector_store = build_faiss_index(chunks, model_name)
    bm25, warning = build_bm25_index(chunks)
    assert bm25 is not None, warning
    index_s = time.perf_counter() - index_started
    indexes = SearchIndexes(
        faiss=vector_store,
        bm25=bm25,
        bm25_warning=warning,
        chunks=chunks,
    )
    return IndexedCorpus(
        chunks=chunks,
        indexes=indexes,
        pdf_count=len(paths),
        page_total=page_total,
        ingest_s=ingest_s,
        index_s=index_s,
    )


def ask(corpus: IndexedCorpus, question: str):
    """Retrieve with the configured hybrid search, then write a dummy answer."""
    settings = load_retrieval_settings()
    yaml_config = load_yaml_config()
    ui = (yaml_config.get("rag") or {}).get("ui") or {}
    retrieved = run_pipeline(
        question,
        indexes=corpus.indexes,
        config=settings.config,
        options=RetrieveOptions(
            strategy=settings.strategy,
            limit=settings.config.fetch_k,
            hard_section_filter=settings.hard_context_filter,
            section_min_chunks=settings.context_min_chunks,
            use_page_separators=True,
        ),
    )
    enough, _gap = context_sufficient_for_query(question, retrieved.context)
    if settings.context_sufficiency_guard and not enough:
        answer = INSUFFICIENT_CONTEXT_ANSWER
    else:
        answer = _generate_answer(retrieved.context, question, dummy_mode=True)
    sources = build_sources_payload(
        retrieved.retrieved_docs,
        query=question,
        answer=answer,
        display_max=int(ui.get("sources_display_max", 3)),
        preview_chars=int(ui.get("source_preview_chars", 280)),
    )
    return retrieved, answer, sources


def _assert_target_hit(corpus: IndexedCorpus, target: TargetClause) -> float:
    started = time.perf_counter()
    retrieved, answer, sources = ask(corpus, target.question)
    elapsed = time.perf_counter() - started
    hits = [
        doc
        for doc in retrieved.retrieved_docs
        if doc.metadata.get("source") == target.source and doc.metadata.get("page") == target.page
    ]
    assert hits, (
        f"{target.question!r} missed {target.source} page {target.page}; "
        f"got {[format_citation(doc) for doc in retrieved.retrieved_docs]}"
    )
    citation = format_citation(hits[0])
    assert citation == f"{target.source}, page {target.page}"
    assert target.token in hits[0].page_content
    assert answer
    assert sources, "a matching answer should keep a source card"
    assert any(entry.get("page") == target.page for entry in sources)
    return elapsed


def _assert_refusal(corpus: IndexedCorpus) -> float:
    started = time.perf_counter()
    _retrieved, answer, sources = ask(corpus, OUT_OF_SCOPE_QUESTION)
    elapsed = time.perf_counter() - started
    assert answer == INSUFFICIENT_CONTEXT_ANSWER
    assert sources == []
    return elapsed


def _run_corpus(tmp_path: Path, spec: CorpusSpec) -> None:
    assert spec.page_total in {400, 750}
    paths = build_corpus(tmp_path, spec)
    assert len(paths) == spec.pdf_count
    corpus = ingest_and_index(paths)
    assert corpus.pdf_count == spec.pdf_count
    assert corpus.page_total == spec.page_total
    query_times = [_assert_target_hit(corpus, target) for target in spec.targets]
    refuse_s = _assert_refusal(corpus)
    print(
        f"{spec.name}: pdfs={corpus.pdf_count} pages={corpus.page_total} "
        f"chunks={len(corpus.chunks)} ingest={corpus.ingest_s:.2f}s "
        f"index={corpus.index_s:.2f}s queries={sum(query_times):.2f}s "
        f"refusal={refuse_s:.2f}s"
    )


def test_ten_pdf_corpus_ingests_and_answers(tmp_path: Path) -> None:
    """Ten pdf corpus ingests and answers."""
    spec = _corpus_10()
    assert spec.pdf_count == 10
    assert spec.page_total == 400
    _run_corpus(tmp_path, spec)


def test_twenty_pdf_corpus_ingests_and_answers(tmp_path: Path) -> None:
    """Twenty pdf corpus ingests and answers."""
    spec = _corpus_20()
    assert spec.pdf_count == 20
    assert spec.page_total == 750
    _run_corpus(tmp_path, spec)
