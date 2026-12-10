"""Shared, page copy: the visitor sentences and the small rules that pick between them.

No Streamlit here. The painting that uses these lines lives in shared.page_chrome.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

# Visitor-facing lines for the pilot. The page script looks them up by key.
CLIENT_COPY = {
    "hero_kicker": "Imagine you run a small agency in Berlin.",
    "hero_title": (
        "A new partner sends you a confidentiality agreement (an NDA) to sign by Friday."
    ),
    "hero_lead": (
        "Get the answers you care about in seconds, with the page that proves each one."
    ),
    "privacy_lead": "Your document stays private.",
    "privacy_one_liner": "Only the passages needed go to the AI, never the whole file.",
    "privacy_summary_hosted": (
        "Only the passages needed for the answer go to the AI. "
        "The question is kept for two days, then dropped."
    ),
    "privacy_summary_memory": (
        "Answers are prepared on this server. The question is kept for two days, then dropped."
    ),
    "chat_ready": "Ask about this document…",
    "chat_indexing": "Reading the document…",
    "chat_waiting": "The sample NDA is loading…",
    "doc_empty": "Loading the sample NDA…",
    "doc_reading": "Reading {name}: {step}",
    "doc_ready": "NDA · Acme Corp × Beta Labs · {pages} pages",
    "doc_ready_named": "{name} · {pages} pages",
    "doc_answering": "Looking through the document",
    "doc_timeout": "That took too long, so I stopped. Please ask again.",
    "sample_button": "Use sample NDA",
    "sample_missing": "The sample NDA is not available in this build.",
    "own_pdf_link": "Try your own PDF",
    "own_pdf_help": (
        "Replace the sample with a PDF from your computer. "
        "Do not upload real company files on the shared pilot."
    ),
    "ask_button": "Ask",
    "empty_question": "Please enter a non-empty question.",
    "no_extractable_text": "No extractable text in this PDF. Try a file with selectable text.",
    "retrieval_failed": (
        "I couldn't retrieve relevant document chunks right now. Please try again."
    ),
    "no_answer": "I could not generate an answer at this time. Please try again.",
    "generation_failed": "I couldn't generate an answer right now.",
    "no_sources": "Searched the document",
    "checked_pages": "Searched all {n} pages",
    "checked_one_page": "Searched the whole page",
    "sample_preload_error": "Could not load the sample NDA.",
    "pdf_unreadable": "We couldn't read this PDF. Try another file.",
    "upload_limit_hint": "PDFs up to {limit}.",
    "upload_too_large": "That PDF is larger than {limit}. Please choose a smaller file.",
    "usage_cap": (
        "This demo has reached its limit for now. "
        "Please try again later, or book a short call and I'll walk you through it."
    ),
    "booking_prompt": "Want this on your documents?",
    "booking_action": "Message me on Upwork.",
    "progress_prepare": "preparing",
    "progress_extract": "extracting text",
    "progress_chunk": "preparing the index",
    "progress_embed": "building the search index",
    "progress_index": "indexing",
    "chat_blocked_indexing": ("Still reading the document. Wait until you can type, then ask."),
    "chat_blocked_empty": "The sample NDA is still loading. Try again in a moment.",
    "privacy_badge_hosted": "Privacy",
    "privacy_hosted": (
        "This chat stays in this browser session. "
        "Only the passages used for an answer go to {vendor}. "
        "The question text is kept for two days, then dropped. "
        "A short preview is written to the server log while an answer is prepared."
    ),
    "privacy_memory": (
        "This chat stays in this browser session. "
        "Answers are prepared on this server. "
        "The question text is kept for two days, then dropped. "
        "A short preview is written to the server log while an answer is prepared."
    ),
    "sample_tag": "Sample",
    "model_available": "available for your project",
    "tour_invite": "Type your own question below.",
    "open_pdf": "Open PDF",
    "empty_ask_hint": "Type a question or pick one above.",
    "side_card_prompt": "Want this for your documents?",
    "side_card_action": "Book a call",
    "model_note": "for your project",
}

_LOCK_SVG = (
    '<svg viewBox="0 0 24 24" width="16" height="16">'
    '<rect x="6" y="10" width="12" height="9" rx="1.6" fill="none" '
    'stroke="currentColor" stroke-width="1.6"/>'
    '<path d="M8.5 10V8a3.5 3.5 0 0 1 7 0v2" fill="none" '
    'stroke="currentColor" stroke-width="1.6"/>'
    "</svg>"
)


def loading_card_html() -> str:
    """The busy card that sits where the answer will appear."""
    return (
        '<div class="app-loading" hidden>'
        '<p class="app-loading__label">Looking through the document…</p>'
        '<span class="app-loading__bar" aria-hidden="true"></span>'
        "</div>"
    )


def model_privacy_row_html() -> str:
    """One muted line. Claude stays selected. The other names do not switch."""
    return (
        '<div class="app-model-line">'
        '<details class="app-model-pill">'
        "<summary>Claude (this demo)</summary>"
        "<ul>"
        "<li>OpenAI, on request</li>"
        "<li>Grok, on request</li>"
        "<li>Mistral (EU), on request</li>"
        "</ul>"
        "</details>"
        '<span class="app-model-line__rest">'
        '<span aria-hidden="true"> · </span>'
        '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true">'
        '<rect x="6" y="10" width="12" height="9" rx="1.6" fill="none" '
        'stroke="currentColor" stroke-width="1.7"/>'
        '<path d="M8.5 10V8a3.5 3.5 0 0 1 7 0v2" fill="none" '
        'stroke="currentColor" stroke-width="1.7"/>'
        "</svg>"
        "<span>Your document stays private.</span>"
        "</span></div>"
    )


def privacy_line_html() -> str:
    """Lock, a navy lead, then the short sentence. One compact row."""
    lead = CLIENT_COPY["privacy_lead"]
    rest = CLIENT_COPY["privacy_one_liner"]
    return (
        '<p class="app-meta__row app-privacy-line">'
        '<span class="app-meta__icon" aria-hidden="true">'
        f"{_LOCK_SVG}</span>"
        '<span class="app-privacy-line__text">'
        f'<strong class="app-privacy-line__lead">{lead}</strong> '
        f'<span class="app-privacy-line__rest">{rest}</span>'
        "</span></p>"
    )


# Always on screen. The marks move. The labels do not.
PROGRESS_STEPS = (
    "The story",
    "Answers with the page",
    "Says when it doesn't know",
    "Your turn",
    "Let's talk",
)

# The sample NDA on disk. Visitors see SAMPLE_DOCUMENT_TITLE, never this filename.
SAMPLE_FILE_NAME = "sample-nda.pdf"
SAMPLE_DOCUMENT_TITLE = "Confidentiality agreement · Acme Corp × Beta Labs"

# Questions for Your turn. Each one is in the sample NDA, and none is a scripted step.
YOUR_TURN_CHIPS = (
    {
        "label": "Which law applies?",
        "question": "Which law applies?",
        "prompt": "Which law applies?",
        "hint": "The answer names the page.",
    },
    {
        "label": "What counts as confidential?",
        "question": "What counts as confidential?",
        "prompt": "What counts as confidential?",
        "hint": "The answer names the page.",
    },
    {
        "label": "Who may see the information?",
        "question": "Who may see the information?",
        "prompt": "Who may see the information?",
        "hint": "The answer names the page.",
    },
)

# Two questions the sample NDA answers; one it does not. The scripted steps use these.
STARTER_CHIPS = (
    {
        "label": "How long does this last?",
        "question": "How long does this last?",
        "prompt": "Ask first: How long does this last?",
        "hint": "You'll get the answer and the exact page it comes from.",
    },
    {
        "label": "Which law applies?",
        "question": "Which law applies?",
        "prompt": "Next: Which law applies?",
        "hint": "You'll get the answer and the exact page it comes from.",
    },
    {
        "label": "What's the penalty fee?",
        "question": "What's the penalty fee?",
        "prompt": "Now try something it doesn't cover: What's the penalty fee?",
        "hint": "Watch it say so instead of guessing.",
    },
)

BOOKING_URL_ENV = "DEMO_BOOKING_URL"

PORTFOLIO_URL = "https://roxanatapia.dev/"
CONTACT_EMAIL = "hello@roxanatapia.dev"
CASE_URL = "https://roxanatapia.dev/cases/pdf-chat"
BOOKING_PAGE_URL = (
    "https://calendar.google.com/calendar/appointments/schedules/"
    "AcZssZ3r5LJ7bPLsMMNRH2fcH9DkzDNTf8oA8XIg0NX9aNpoKezPGMN2Z2OTD-baqG9XoB5vfehzJnzt?gv=true"
)

# Names the visitor sees. The setting values stay anthropic / openai / xai.
_HOSTED_VENDORS = {
    "anthropic": "Claude",
    "openai": "OpenAI",
    "xai": "Grok",
}


def next_tour_step(messages: list[dict] | None) -> dict[str, str] | None:
    """The one tour step still waiting, or None when the three are done."""
    left = remaining_starter_chips(messages)
    return left[0] if left else None


def privacy_summary_for_provider(provider: str) -> str:
    """One short line under the scripted Ask button. The dialog has the rest."""
    name = (provider or "").strip().lower()
    if name in _HOSTED_VENDORS:
        return CLIENT_COPY["privacy_summary_hosted"]
    return CLIENT_COPY["privacy_summary_memory"]


def privacy_line_for_provider(provider: str) -> str:
    """One accurate privacy line for the active generator. Do not overclaim."""
    name = (provider or "").strip().lower()
    vendor = _HOSTED_VENDORS.get(name)
    if vendor:
        return CLIENT_COPY["privacy_hosted"].format(vendor=vendor)
    return CLIENT_COPY["privacy_memory"]


def privacy_badge_for_provider(provider: str) -> str:
    """Collapsed lock-badge label. Do not call a hosted model private."""
    return CLIENT_COPY["privacy_badge_hosted"]


def hosted_model_menu(provider: str) -> dict[str, object]:
    """The hosted name in use, plus the other names. Nothing here switches models.

    Story: a quiet line says which hosted AI answers.
    Steps: map the provider, then list the other two.
    Downstream: the ask box paints this as text, not a control.
    """
    # Step 1: the configured name. An unknown provider stays on the default.
    names = tuple(_HOSTED_VENDORS.items())
    current = _HOSTED_VENDORS.get((provider or "").strip().lower(), "Claude")
    # Step 2: the rest, in a fixed order, with no action attached.
    others = [label for _key, label in names if label != current]
    return {
        "current": current,
        "heading": CLIENT_COPY["model_available"],
        "others": others,
    }


def booking_url(raw: str | None = None) -> str:
    """Upwork profile from env, or empty. Blank hides the whole line."""
    if raw is None:
        raw = os.getenv(BOOKING_URL_ENV)
    return (raw or "").strip()


def booking_cta(url: str | None = None) -> dict[str, str | None]:
    """Copy for the post-third-answer line. ``href`` is None when the env is blank."""
    href = booking_url(url)
    if not href:
        return {"prompt": "", "action": "", "href": None}
    return {
        "prompt": CLIENT_COPY["booking_prompt"],
        "action": CLIENT_COPY["booking_action"],
        "href": href,
    }


# Shown when the engine says the document does not cover the question.
# The engine sentence stays in retrieval. This is the line the visitor reads.
VISITOR_NOT_FOUND = (
    "This document doesn't cover that. I only answer from what's on its pages, "
    "so you'll never get a guess."
)


def visitor_dash(text: str) -> str:
    """Hyphen with spaces, the dash the rest of the visitor copy uses.

    Story: a heading such as Section 4 should read like the other lines.
    Steps: turn en and em dashes into a hyphen, then keep one space on each side.
    """
    cleaned = (text or "").replace("\u2014", " - ").replace("\u2013", " - ")
    return re.sub(r"\s+-\s+", " - ", cleaned)


def visitor_not_found(answer: str, question: str = "", *, refusal: bool = False) -> str | None:
    """The visitor not-found line, or None when this is a normal answer.

    Story: the engine has its own refusal sentence. The demo shows a calmer one.
    Steps: trust the refusal flag, or the engine's own check. Leave every other
    answer untouched.
    """
    from ai_doc.rag.answer.checks import is_insufficient_answer

    if refusal or is_insufficient_answer(answer, question or None):
        return VISITOR_NOT_FOUND
    return None


def should_show_booking(url: str | None = None) -> bool:
    """Hide the booking line when DEMO_BOOKING_URL is blank."""
    return bool(booking_url(url))


def human_document_name(file_name: str) -> str:
    """A name a person can read. Sample files keep their story title, not the filename."""
    raw = (file_name or "").strip()
    if raw in {SAMPLE_FILE_NAME, "acme-beta-labs-nda.pdf"}:
        return SAMPLE_DOCUMENT_TITLE
    stem = Path(raw).stem.replace("_", " ").replace("-", " ")
    words = [word for word in stem.split() if word and word.lower() != "pdf"]
    if not words:
        return "Document"
    return " ".join(word[:1].upper() + word[1:] for word in words)


def sample_document_line(pages: int) -> str:
    """The loaded sample card. The page count is this sample PDF."""
    if pages > 0:
        return CLIENT_COPY["doc_ready"].format(pages=pages)
    return SAMPLE_DOCUMENT_TITLE


def walkthrough_score(messages: list[dict] | None) -> str | None:
    """End-card line. Numbers are this sample walkthrough, not a general claim."""
    tally = walkthrough_tally(messages)
    if tally is None:
        return None
    return (
        f"{tally['questions']} questions · {tally['sources']} sources · {tally['honest']} honest no"
    )


def walkthrough_tally(messages: list[dict] | None) -> dict[str, int] | None:
    """Counts for the sample end card, or None until all three starter questions have answers."""
    from ai_doc.rag.answer.checks import is_insufficient_answer

    wanted = [chip["question"] for chip in STARTER_CHIPS]
    found: dict[str, dict] = {}
    for user, assistant in _walkthrough_pairs(messages):
        question = ((user or {}).get("content") or "").strip()
        if question in wanted:
            found[question] = assistant
    if any(question not in found for question in wanted):
        return None
    honest = 0
    sources = 0
    for question in wanted:
        assistant = found[question]
        answer = assistant.get("content") or ""
        refusal = bool(assistant.get("refusal")) or is_insufficient_answer(answer, question)
        if refusal:
            honest += 1
        if refusal or assistant.get("sources"):
            sources += 1
    return {"questions": len(wanted), "sources": sources, "honest": honest}


def _walkthrough_pairs(messages: list[dict] | None) -> list[tuple[dict | None, dict]]:
    """Group the transcript into question and answer pairs for the end card."""
    pairs: list[tuple[dict | None, dict]] = []
    pending: dict | None = None
    for message in messages or []:
        if message.get("role") == "user":
            pending = message
            continue
        if message.get("role") == "assistant":
            pairs.append((pending, message))
            pending = None
    return pairs


def remaining_starter_chips(messages: list[dict] | None) -> list[dict[str, str]]:
    """Starter questions the visitor has not asked yet."""
    done = answered_questions(messages)
    return [chip for chip in STARTER_CHIPS if chip["question"] not in done]


def answered_questions(messages: list[dict] | None) -> set[str]:
    """Questions that already have an assistant reply in this session."""
    answered: set[str] = set()
    pending = ""
    for message in messages or []:
        role = (message or {}).get("role")
        content = ((message or {}).get("content") or "").strip()
        if role == "user":
            pending = content
        elif role == "assistant" and pending:
            answered.add(pending)
            pending = ""
    return answered


def should_show_starter_chips(
    messages: list[dict] | None,
    query: str | None = None,
    *,
    chat_ready: bool = True,
) -> bool:
    """The three sample questions stay once the index is ready.

    They stay off while the document is still loading. A tap does not remove
    a chip. ``messages`` and ``query`` are unused so callers can keep passing them.
    """
    del messages
    if not chat_ready:
        return False
    # A question in flight hides the chips so they cannot linger grey.
    if (query or "").strip():
        return False
    return True


def progress_marks(
    messages: list[dict] | None,
    *,
    page_checked: bool,
) -> list[str]:
    """One mark per step: done, current, or waiting.

    Story: the labels never change. Only the highlight and the checks move.
    Steps: a question checks the ask step, a cited page checks the page step,
    and the uncovered question checks the last step.
    """
    # Step 1: what this session has already done.
    asked = answered_questions(messages)
    fee = STARTER_CHIPS[2]["question"]
    # Asking shows the cited page, so the old page step is no longer its own mark.
    _ = page_checked
    done = [bool(asked), bool(asked), fee in asked, False, False]
    # Step 2: the first unfinished step is the one in progress.
    current = next((index for index, ready in enumerate(done) if not ready), None)
    marks: list[str] = []
    for index, ready in enumerate(done):
        if ready:
            marks.append("done")
        elif index == current:
            marks.append("current")
        else:
            marks.append("waiting")
    return marks


def should_preload_sample(*, own_pdf_mode: bool, has_upload: bool, is_indexed: bool) -> bool:
    """True on first paint when the visitor has not chosen their own PDF."""
    return not own_pdf_mode and not has_upload and not is_indexed


def sample_preload_error_copy() -> dict[str, str]:
    """Short error plus the retry button label when sample preload fails."""
    return {
        "error": CLIENT_COPY["sample_preload_error"],
        "retry": CLIENT_COPY["sample_button"],
    }


def checked_all_pages_note(pages: int, *, any_blank: bool = False) -> str:
    """Refusal footnote: count pages that produced text; hedge if any were blank."""
    if any_blank or pages <= 0:
        return CLIENT_COPY["no_sources"]
    if pages == 1:
        return CLIENT_COPY["checked_one_page"]
    return CLIENT_COPY["checked_pages"].format(n=pages)
