"""Mark an operator session on Streamlit's index before first paint.

Story: the edge sends X-Ops-Ok on the document request. Static index.html
cannot see that header, so the static-file handler rewrites the page with
data-operator="true" and the kit heartbeat script. Visitors stay unchanged.
Steps: detect the header, rewrite the index bytes, give that page its own etag.
Downstream: patch_index.py copies this file into Streamlit and wraps the handler.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

OPS_HEADER = "X-Ops-Ok"
HEARTBEAT_SRC = "/app/demo-kit/ops-heartbeat.js"


def transform_index(raw: bytes, *, operator: bool, script_src: str = HEARTBEAT_SRC) -> bytes:
    """Return index bytes, with the operator flag and heartbeat when requested.

    Story: visitors keep the file as patched. An operator page needs the flag
    and the heartbeat script, and a second pass must not add them twice.
    Steps: leave visitors alone, set the flag, then add the script.
    """
    if not operator:
        return raw
    text = raw.decode("utf-8")
    # Step 1: the flag tells the kit CSS to show Log out.
    if 'data-operator="' not in text:
        text = text.replace("<html", '<html data-operator="true"', 1)
    # Step 2: the heartbeat is the operator session mark.
    if "ops-heartbeat.js" not in text:
        tag = f'<script src="{script_src}"></script>\n'
        text = text.replace("</body>", f"{tag}</body>", 1)
    return text.encode("utf-8")


def _header_name(item: Any) -> bytes:
    """Starlette stores header names as lowercase bytes."""
    key = item[0]
    if isinstance(key, str):
        return key.encode("latin-1")
    return key


def _request_is_operator(scope: Mapping[str, Any]) -> bool:
    """True when the ASGI scope carries the operator header.

    Story: only a request with X-Ops-Ok is an operator visit.
    Steps: read the header list, compare each name, stop at the first match.
    """
    raw = scope.get("headers")
    if not isinstance(raw, list):
        return False
    # Step 1: names arrive as lowercase bytes.
    wanted = b"x-ops-ok"
    for item in raw:
        if _header_name(item).lower() == wanted:
            return True
    return False


def _is_index_file(handler: Any, response: Any) -> bool:
    """True when this response is the static index file, not another asset."""
    path = getattr(response, "path", None)
    index = getattr(handler, "_index_path", None)
    if not isinstance(path, (str, os.PathLike)) or not isinstance(index, (str, os.PathLike)):
        return False
    return os.path.realpath(path) == os.path.realpath(index)


def _operator_etag(response: Any, body: bytes) -> str:
    """An etag that cannot collide with the visitor index.

    Story: caches must not mix the visitor page and the operator page.
    Steps: keep the file etag when there is one, otherwise hash the body, then mark it.
    """
    headers = getattr(response, "headers", None)
    current = ""
    if headers is not None:
        current = str(headers.get("etag") or "")
    # Step 1: Keep the file etag and mark it, so caches do not mix the pages.
    if current.endswith('"'):
        return current[:-1] + '-ops"'
    if current:
        return current + "-ops"
    digest = hashlib.sha256(body).hexdigest()[:16]
    return f'"{digest}-ops"'


def _operator_headers(response: Any, body: bytes) -> dict[str, str]:
    """Copy response headers, then set the operator length and etag."""
    headers = {
        key: value
        for key, value in response.headers.items()
        if key not in {"content-length", "content-type"}
    }
    headers["etag"] = _operator_etag(response, body)
    return headers


def _operator_index_response(handler: Any, response: Any, scope: Mapping[str, Any]) -> Any:
    """Return the operator index, or the original response for everyone else.

    Story
    -----
    The edge sends X-Ops-Ok on the document request. Static index.html cannot
    see that header, so an operator response is built from the file bytes.
    Visitors and other files keep the stock response.

    Steps
    -----
    1. Leave the response alone unless it is the index for an operator
    2. Rewrite the file bytes and give them their own etag

    Downstream
    ----------
    `wrap_static_handler` calls this from the Starlette static handler.
    """
    # Step 1: Visitors and assets stay on the file Streamlit already chose.
    if not _request_is_operator(scope) or not _is_index_file(handler, response):
        return response
    # Step 2: The operator page is longer than the file, so the length and etag change.
    from starlette.responses import Response

    raw = Path(os.path.realpath(response.path))
    body = transform_index(raw.read_bytes(), operator=True)
    return Response(
        content=body,
        status_code=response.status_code,
        headers=_operator_headers(response, body),
        media_type="text/html",
    )


def wrap_static_handler(create_handler: Callable[..., Any]) -> Callable[..., Any]:
    """Return a static-handler factory that rewrites index.html for operators.

    Story
    -----
    Streamlit 1.68 serves static files with Starlette. Tornado's
    StaticFileHandler is gone. This wrapper keeps the operator index on
    X-Ops-Ok, and leaves every other file on the stock handler.

    Steps
    -----
    1. Build the stock handler
    2. Replace get_response so an operator index is rewritten
    3. Return that same handler

    Downstream
    ----------
    `install_server_hook` assigns this over `create_streamlit_static_handler`.
    """

    def create_static_handler(directory: str, base_url: str | None) -> Any:
        # Step 1: Build the stock handler.
        handler = create_handler(directory, base_url)
        original_get_response = handler.get_response

        async def get_response(path: str, scope: Mapping[str, Any]) -> Any:
            # Step 2: Serve the file, then rewrite an operator index.
            response = await original_get_response(path, scope)
            return _operator_index_response(handler, response, scope)

        handler.get_response = get_response
        # Step 3: Other files stay on the stock path.
        return handler

    return create_static_handler
