"""Tour, copy: the visitor sentences, chips, and links.

No Streamlit here. The rules that pick between these lines live in tour.copy.pick_sentence.
"""

from __future__ import annotations

# Days a stored question may stay. Visitor copy, the README, and the usage store share this.
QUESTION_KEEP_DAYS = 2

# Visitor-facing lines for the pilot. The page script looks them up by key.
CLIENT_COPY = {
    "hero_kicker": "Imagine you run a small agency in Berlin.",
    "hero_title": (
        "A new partner sends you a confidentiality agreement (an NDA) to sign by Friday."
    ),
    "hero_lead": ("Get the answers you care about in seconds, with the page that proves each one."),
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
    "usage_store_failed": "Something went wrong on our side. Please try again in a moment.",
    "booking_prompt": "Want this on your documents?",
    "booking_action": "Message me on Upwork.",
    "progress_prepare": "preparing",
    "progress_extract": "extracting text",
    "progress_chunk": "preparing the index",
    "progress_embed": "building the search index",
    "progress_index": "indexing",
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
    "open_pdf": "Open PDF",
    "model_note": "for your project",
}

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

PORTFOLIO_URL = "https://roxanatapia.dev/"
CONTACT_EMAIL = "hello@roxanatapia.dev"
CASE_URL = "https://roxanatapia.dev/cases/pdf-chat"
BOOKING_PAGE_URL = (
    "https://calendar.google.com/calendar/appointments/schedules/"
    "AcZssZ3r5LJ7bPLsMMNRH2fcH9DkzDNTf8oA8XIg0NX9aNpoKezPGMN2Z2OTD-baqG9XoB5vfehzJnzt?gv=true"
)

# Shown when the engine says the document does not cover the question.
# The engine sentence stays in retrieval. This is the line the visitor reads.
VISITOR_NOT_FOUND = (
    "This document doesn't cover that. I only answer from what's on its pages, "
    "so you'll never get a guess."
)
