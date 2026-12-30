"""Tour, style: load the demo CSS and the waiting-state client into the page.

Bundle order:
- CSS: tokens.css, then page/page.css, screens/story.css, screens/done.css,
  chat/chat.css, pdf_view/document.css, answer_card/answer.css
- JS: chat/chat.js, pdf_view/document.js, page/form.js, chat/scroll.js, page/page.js

The inject helpers live in inject.py.
"""

from tour.style.inject import _HIDE_SIDEBAR_CSS as _HIDE_SIDEBAR_CSS
from tour.style.inject import _THEME_CSS as _THEME_CSS
from tour.style.inject import STATIC_URL as STATIC_URL
from tour.style.inject import ask_pending_source as ask_pending_source
from tour.style.inject import inject_ask_pending_client as inject_ask_pending_client
from tour.style.inject import inject_theme as inject_theme

__all__ = [
    "STATIC_URL",
    "ask_pending_source",
    "inject_ask_pending_client",
    "inject_theme",
]
