"""Phase D, cite: store the reply and paint the answer cards with sources.

Front door for the cite stage. Code outside this folder imports only from here.
"""

from .answer_text import (
    build_sources_payload,
    dev_panel_title,
    display_answer_parts,
    paired_turns,
    question_preview,
    strip_headline_markup,
)
from .cards import (
    append_chat_message,
    keep_earlier_answers,
    paint_idle_answers,
    paint_one_question,
    render_generation_error_banner,
    seed_capture_storyboard,
)
from .sources_panel import render_answer_card, source_chip_label
from .store_reply import save_answer_and_repaint
from .timing import (
    answer_timing_line,
    format_elapsed_ms,
    live_timing_html,
    response_timing_caption,
)

__all__ = [
    "answer_timing_line",
    "append_chat_message",
    "build_sources_payload",
    "dev_panel_title",
    "display_answer_parts",
    "format_elapsed_ms",
    "keep_earlier_answers",
    "live_timing_html",
    "paired_turns",
    "paint_idle_answers",
    "paint_one_question",
    "question_preview",
    "render_answer_card",
    "render_generation_error_banner",
    "response_timing_caption",
    "seed_capture_storyboard",
    "source_chip_label",
    "save_answer_and_repaint",
    "strip_headline_markup",
]
