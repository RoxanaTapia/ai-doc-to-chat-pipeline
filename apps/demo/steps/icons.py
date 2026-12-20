"""Small icons shared by the chat frame."""

from __future__ import annotations


def bulb() -> str:
    """A small outline lightbulb in the accent color."""
    return (
        '<svg viewBox="0 0 24 24" width="14" height="14" aria-hidden="true">'
        '<path fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" '
        'd="M9.2 18h5.6M10.2 21h3.6"/>'
        '<path fill="none" stroke="currentColor" stroke-width="1.6" '
        'd="M12 3.2a5.6 5.6 0 0 0-3 10.2c.5.4.8 1 .8 1.6v1.2h4.4'
        'v-1.2c0-.6.3-1.2.8-1.6A5.6 5.6 0 0 0 12 3.2z"/>'
        "</svg>"
    )


def spark() -> str:
    """A small accent starburst."""
    return (
        '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">'
        '<g fill="none" stroke="currentColor" stroke-width="1.35" stroke-linecap="round">'
        '<path d="M8 1.1v3.1M8 11.8v3.1M1.1 8h3.1M11.8 8h3.1"/>'
        '<path d="M3.1 3.1l2.2 2.2M10.7 10.7l2.2 2.2M12.9 3.1l-2.2 2.2M5.3 10.7l-2.2 2.2"/>'
        "</g></svg>"
    )
