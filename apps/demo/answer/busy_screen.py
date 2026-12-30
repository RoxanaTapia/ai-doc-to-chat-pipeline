"""Phase D, answer: the typing line the look-up hands to the saved reply.

The live tour builds this line in the chat step. The store then clears the
placeholders after the reply is written.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

from streamlit.delta_generator import DeltaGenerator
from streamlit.runtime.scriptrunner import ScriptRunContext

from shared.models import elapsed_ms


@dataclass(frozen=True)
class TypingLine:
    """Placeholders under the question while the look-up runs."""

    timer_placeholder: DeltaGenerator
    typing_slot: DeltaGenerator
    stop_timer: threading.Event
    script_ctx: ScriptRunContext | None
    started: float

    def elapsed_ms(self) -> float:
        """Milliseconds since the typing line opened."""
        return elapsed_ms(self.started)
