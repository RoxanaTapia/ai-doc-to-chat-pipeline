"""Document: the page entry. Sample or upload, then make it searchable.

Flow, in order:
1. load_sample: first-paint sample NDA
2. take_upload: picker, cache, size cap
3. upload_limits: who may upload and how large a PDF may be
4. make_searchable: extract, chunk, and index
5. status: the one line that says when they can ask

The tour needs the status slot and the upload it saw.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from streamlit.delta_generator import DeltaGenerator

from document.load_sample import (
    enforce_sample_only,
    load_sample_index,
    preload_sample_nda,
    render_sample_preload_error,
)
from document.make_searchable import index_document
from document.status import document_is_indexed, render_document_status
from document.take_upload import (
    paint_document_header,
    reset_when_file_removed,
    resolve_upload,
    show_upload_limit_message,
    take_pdf_upload,
)
from document.upload_limits import upload_controls_open
from setup.settings import DemoSettings
from tour.page.page_chrome import request_is_operator


@dataclass(frozen=True)
class DocumentView:
    """What the tour needs from the document load."""

    status_slot: DeltaGenerator
    uploaded_file: Any
    resolved_upload: tuple[bytes, str] | None
    chat_ready: bool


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


def render_document(*, settings: DemoSettings) -> DocumentView:
    """Load the sample or the visitor's PDF and make it searchable.

    Story: visitors get the sample NDA on first paint; operators may upload.
    Steps: gate uploads, paint the header row, take an upload, paint status,
    then index whatever document this session holds.
    Downstream: ``chat_ready`` turns on the ask box; ``status_slot`` is the
    line the ask phase paints "answering" into.
    """
    # Step 1: preload already ran. This column only paints status and the uploader.
    operator = request_is_operator()
    upload_open = upload_controls_open(operator=operator)
    # Step 2: the status line. The story and the viewer are painted around this phase.
    status_slot = paint_document_header(upload_open=upload_open)
    # Step 3: the uploader, its size cap, and a removed file.
    uploaded_file = take_pdf_upload(upload_open=upload_open)
    show_upload_limit_message()
    reset_when_file_removed(uploaded_file)
    # Step 4: status line, then index. The page sheet paints later, from the cite phase.
    resolved_upload = resolve_upload(uploaded_file)
    render_document_status(
        uploaded_file=uploaded_file,
        resolved_upload=resolved_upload,
        slot=status_slot,
    )
    render_sample_preload_error()
    if resolved_upload is not None:
        index_document(resolved_upload, status_slot=status_slot, settings=settings)
    return DocumentView(
        status_slot=status_slot,
        uploaded_file=uploaded_file,
        resolved_upload=resolved_upload,
        chat_ready=document_is_indexed(),
    )
