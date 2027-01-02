"""PDF: load the sample or upload when the page opens.

Flow, in order:
1. load_sample: first-paint sample NDA
2. take_upload: picker, cache, size cap
3. upload_limits: who may upload and how large a PDF may be

The tour needs the status slot and the upload it saw.
"""

from __future__ import annotations

from pdf.load_sample import (
    enforce_sample_only,
    load_sample_index,
    preload_sample_nda,
)
from pdf.upload_limits import upload_controls_open
from setup.settings import DemoSettings
from tour.page.footer import request_is_operator


def prepare_document(*, settings: DemoSettings) -> None:
    """Load the sample index before either pane paints.

    Story: the viewer needs the PDF bytes, and the chat needs the index.
    Steps: gate uploads, then preload the sample.
    Downstream: ``render_document`` paints the status in the chat column.
    """
    # Step 1: only operators (or an open demo) get the uploader.
    operator = request_is_operator()
    upload_open = upload_controls_open(operator=operator)
    enforce_sample_only(upload_open=upload_open)
    # Step 2: the sample NDA, from the warm index.
    if preload_sample_nda():
        load_sample_index(settings=settings)
