"""Phase D, cite: store the reply and paint the answer cards with sources.

Front door for the cite stage. Code outside this folder imports only from here.
"""

from .answer_text import (
    _build_sources_payload,
    _dev_panel_title,
    _paired_turns,
    _question_preview,
    _sources_panel_title,
    display_answer_parts,
    headline_number_in_quote,
    split_answer_headline,
    strip_headline_markup,
)
from .cards import (
    _append_chat_message,
    _keep_earlier_answers,
    paint_idle_answers,
    render_generation_error_banner,
    seed_capture_storyboard,
)
from .sources_panel import (
    _render_answer_card,
    source_chip_label,
)
from .store_reply import store_reply
from .timing import (
    _answer_timing_line,
    _format_elapsed_ms,
    _live_timing_html,
    _remember_response_timing,
    _response_timing_caption,
)

__all__ = [
    "_append_chat_message",
    "_answer_timing_line",
    "_build_sources_payload",
    "_dev_panel_title",
    "_format_elapsed_ms",
    "_keep_earlier_answers",
    "_live_timing_html",
    "_paired_turns",
    "_question_preview",
    "_remember_response_timing",
    "_render_answer_card",
    "_response_timing_caption",
    "_sources_panel_title",
    "display_answer_parts",
    "headline_number_in_quote",
    "paint_idle_answers",
    "render_generation_error_banner",
    "seed_capture_storyboard",
    "source_chip_label",
    "split_answer_headline",
    "store_reply",
    "strip_headline_markup",
]
