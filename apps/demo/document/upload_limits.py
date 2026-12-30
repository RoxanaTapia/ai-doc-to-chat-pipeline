"""Document: whether a visitor may upload, and how large a PDF may be.

Operators can always open the picker. Visitors can only when the flag is on.
The page caption and the too-large message both use the same size label.
"""

from __future__ import annotations

from setup.env import upload_max_mb, visitor_uploads_enabled


def upload_controls_open(*, operator: bool) -> bool:
    """Visitors upload only when the flag is on. A signed-in operator always can.

    Story: operators can replace the sample. Visitors can only when the flag is on.
    Steps: allow an operator, otherwise read the visitor flag.
    Downstream: the document page shows or hides the picker.
    """
    # Step 1: a signed-in operator always sees the picker.
    if operator:
        return True
    # Step 2: visitors need the flag.
    return visitor_uploads_enabled()


def upload_max_bytes() -> int:
    """Largest PDF a visitor may send, in bytes."""
    return upload_max_mb() * 1024 * 1024


def upload_limit_label() -> str:
    """Short size for the page, such as ``10 MB``.

    Story: the caption tells the visitor the size limit in plain words.
    Steps: read the megabyte cap and format it.
    Downstream: the upload hint and the too-large message use this label.
    """
    return f"{upload_max_mb()} MB"


def upload_exceeds_cap(size_bytes: int) -> bool:
    """True when the file is larger than the upload cap.

    Story: an oversized PDF is refused before it is indexed.
    Steps: compare the file size with the cap in bytes.
    Downstream: the document page shows the too-large message.
    """
    return int(size_bytes) > upload_max_bytes()
