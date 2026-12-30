from ai_doc.rag.answer.sources import readable_excerpt
from ai_doc.rag.chunking.chunk import Chunk
from ai_doc.rag.retrieve import normalize_scores
from ai_doc.rag.retrieve.context import assemble_context


def test_normalize_scores_scales_to_unit_interval() -> None:
    """Normalize scores scales to unit interval."""
    assert normalize_scores([2.0, 4.0, 6.0]) == [0.0, 0.5, 1.0]


def test_assemble_context_adds_page_separators() -> None:
    """Assemble context adds page separators."""
    docs = [
        (Chunk(page_content="Alpha", metadata={"page": 1}), 0.9),
        (Chunk(page_content="Beta", metadata={"page": 2}), 0.8),
    ]
    text = assemble_context(docs, use_page_separators=True)
    assert "─── Page 1 ───" in text
    assert "Page 2: Beta" in text


def test_readable_excerpt_cuts_on_sentence() -> None:
    """Readable excerpt cuts on sentence."""
    text = "First sentence. Second sentence continues for a while."
    excerpt = readable_excerpt(text, 20)
    assert excerpt.endswith("…")
    assert "First" in excerpt
