import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DEMO_DIR = PROJECT_ROOT / "apps" / "demo"
for _folder in (DEMO_DIR, SRC_DIR):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

from ai_doc.rag import load_rag_prompt  # noqa: E402
from ai_doc.rag.citations import INSUFFICIENT_CONTEXT_ANSWER  # noqa: E402


def _prompt_template() -> str:
    return load_rag_prompt()


def test_rag_prompt_renders_with_context_and_question() -> None:
    rendered = _prompt_template().format(
        context="Chunk 1: Non-compete clause...\nChunk 2: Term and scope...",
        question="Does this document contain a non-compete clause?",
    )

    assert "Extracted context:" in rendered
    assert "Chunk 1: Non-compete clause..." in rendered
    assert "Chunk 2: Term and scope..." in rendered
    assert "User question:" in rendered
    assert "Does this document contain a non-compete clause?" in rendered


def test_rag_prompt_handles_empty_context() -> None:
    rendered = _prompt_template().format(context="", question="Test question?")

    assert "Extracted context:" in rendered
    assert "User question:" in rendered
    assert "Test question?" in rendered


def test_rag_prompt_variables_match_expected_contract() -> None:
    template = _prompt_template()

    rendered = template.format(context="CTX", question="Q?")
    assert "CTX" in rendered
    assert "Q?" in rendered
    missing_question = ""
    try:
        missing_question = template.format(context="CTX")
    except KeyError as exc:
        assert "question" in str(exc)
    assert missing_question == ""


def test_rag_prompt_preserves_multiline_context() -> None:
    multiline_context = (
        "Section 5. Non-compete. Party shall not compete for 3 years.\n"
        "Section 6. Territory. Applies across all EU member states.\n"
        "Section 7. Exceptions. Internal advisory work is allowed."
    )

    rendered = _prompt_template().format(
        context=multiline_context, question="Summarize restrictions."
    )

    assert "3 years" in rendered
    assert "EU member states" in rendered
    assert "Summarize restrictions." in rendered


def test_rag_prompt_includes_reliability_rules() -> None:
    template = load_rag_prompt()

    assert "Never invent section numbers" in template
    assert "must not do" in template
    assert "I agree not to" in template
    assert INSUFFICIENT_CONTEXT_ANSWER in template
    assert "partial or adjacent" in template
    assert "injunctive relief" in template
    near_miss = "no fee is specified; Section 6 allows injunctive relief"
    assert near_miss in template
    assert "Use the exact sentinel sentence instead" in template
    assert "I could not find enough information in the document to answer." not in template
    assert "short one-line answer" in template
    assert "Do not use ### Summary or ### Details headings." in template


def test_streamlit_disables_browser_usage_stats() -> None:
    text = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "gatherUsageStats = false" in text


def test_sample_nda_pdf_is_present() -> None:
    pdf = PROJECT_ROOT / "docs" / "product" / "sample-nda.pdf"
    assert pdf.is_file()
    assert pdf.stat().st_size > 1000


def test_sample_nda_pdf_keeps_storyboard_facts() -> None:
    import pymupdf

    doc = pymupdf.open(PROJECT_ROOT / "docs" / "product" / "sample-nda.pdf")
    pages = [page.get_text() for page in doc]
    full = "\n".join(pages)
    assert len(pages) >= 3
    assert "Convert this file to PDF" not in full
    assert "penalty" not in full.lower()
    assert "three (3) years" in pages[1]
    assert "Section 4" in pages[1]
    assert "Spain" in pages[2]
    assert "Madrid" in pages[2]
    assert "CONFIDENTIALITY AND NON-DISCLOSURE AGREEMENT" in pages[0]
    title_lines = [
        line
        for block in doc[0].get_text("blocks")
        for line in str(block[4]).splitlines()
        if "CONFIDENTIALITY AND NON-DISCLOSURE AGREEMENT" in line
    ]
    assert title_lines, "title should appear as one line on page 1"
    remedies_pages = [text for text in pages if "Remedies" in text]
    assert remedies_pages
    assert all("irreparable" in text for text in remedies_pages)


def test_starter_chips_include_two_hits_and_one_miss() -> None:
    from shared.page_copy import STARTER_CHIPS

    questions = [chip["question"] for chip in STARTER_CHIPS]
    assert questions == [
        "How long does this last?",
        "Which law applies?",
        "What's the penalty fee?",
    ]
    assert [chip["label"] for chip in STARTER_CHIPS] == questions


def test_privacy_line_follows_generator_without_overclaiming() -> None:
    from shared.page_copy import CLIENT_COPY, privacy_line_for_provider

    hosted = (
        "Your PDF and search stay on this server for this browser session; "
        "only the few passages needed for an answer are sent to a hosted model "
        "({vendor}). Cleared when you leave or reset."
    )
    anthropic = privacy_line_for_provider("anthropic")
    assert anthropic == hosted.format(vendor="Anthropic")
    assert "never leave" not in anthropic
    assert "deleted" not in anthropic.lower()
    assert privacy_line_for_provider("openai") == hosted.format(vendor="OpenAI")
    assert privacy_line_for_provider("xai") == hosted.format(vendor="xAI")
    assert "Anthropic" not in privacy_line_for_provider("openai")

    dummy = privacy_line_for_provider("dummy")
    assert dummy == CLIENT_COPY["privacy_memory"]
    assert dummy == (
        "Your PDF is kept only for this browser session, and cleared when you leave or reset."
    )
    assert "never leave" not in dummy
    assert "passages" not in dummy
    assert "deleted" not in dummy.lower()
    assert "never stored" not in dummy
    assert "infrastructure you control" not in CLIENT_COPY["hero_lead"]
    assert CLIENT_COPY["hero_lead"] == (
        "Beta Labs has an NDA from Acme Corp the night before a kickoff. "
        "Tap a question. Each answer shows the page it came from, and how long it took."
    )
