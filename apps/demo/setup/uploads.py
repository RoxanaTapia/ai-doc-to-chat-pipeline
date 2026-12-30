"""Phase A, setup: whether a visitor may upload, and how large a PDF may be."""

from __future__ import annotations

from setup.settings import env_bool, env_int

ALLOW_UPLOAD_ENV = "DEMO_ALLOW_UPLOAD"
UPLOAD_MAX_MB_ENV = "DEMO_UPLOAD_MAX_MB"
DEFAULT_UPLOAD_MAX_MB = 10


def visitor_uploads_enabled() -> bool:
    """True only when DEMO_ALLOW_UPLOAD is turned on. Empty stays off.

    Story: the shared pilot hides the file picker unless an operator turns it on.
    Steps: read the flag, with empty meaning off.
    Downstream: the document header uses this for visitors.
    """
    return env_bool(ALLOW_UPLOAD_ENV, False)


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


def upload_max_mb() -> int:
    """Largest PDF a visitor may send, in megabytes.

    Story: a blank or bad DEMO_UPLOAD_MAX_MB keeps the 10 MB default.
    Steps: read the env cap, with the built-in size as the fallback.
    Downstream: the byte cap and the page label use this number.
    """
    return env_int(UPLOAD_MAX_MB_ENV, DEFAULT_UPLOAD_MAX_MB)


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
