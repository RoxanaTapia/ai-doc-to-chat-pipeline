"""Run one PDFium job while no other thread uses the library.

Story: PDFium is not thread-safe, and Streamlit runs each session in a thread.
Steps: take the process-wide lock, run the job, release the lock.
Downstream: every public PDFium function calls this helper.

Call the public functions from outside a job. The lock is not re-entrant,
and the job returns before the lock is released.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

_PDFIUM_LOCK = threading.Lock()


def run_pdfium(job: Callable[[], T]) -> T:
    """Run one PDFium job while no other thread uses the library.

    Story: two threads in PDFium at once can crash or corrupt memory.
    Steps: take the process-wide lock, run the job, release the lock.
    Downstream: every public function in this module calls this helper.

    Call the public functions from outside a job. The lock is not re-entrant,
    and the job returns before the lock is released.
    """
    # Step 1: one lock for the whole process.
    with _PDFIUM_LOCK:
        # Step 2: the job closes every PDFium object before it returns.
        return job()
