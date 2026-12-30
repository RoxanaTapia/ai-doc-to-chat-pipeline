"""Switches for tests and stills. A visitor session never sets them.

``?tour=open`` with ``DEMO_STUB_LLM=1`` opens Your turn.
``DEMO_HOLD_WAIT=1`` pauses before a scripted look-up.
``DEMO_CAPTURE_STORYBOARD=1`` paints canned answers for stills.
"""

from __future__ import annotations

import os
import time

from setup.env import env_bool


def dummy_generator_only() -> bool:
    """True when USE_DUMMY_GENERATOR is on. Empty stays off."""
    return env_bool("USE_DUMMY_GENERATOR", False)


def stub_llm_on() -> bool:
    """True only when DEMO_STUB_LLM is exactly 1."""
    return os.getenv("DEMO_STUB_LLM") == "1"


def hold_wait_on() -> bool:
    """True only when DEMO_HOLD_WAIT is exactly 1."""
    return os.getenv("DEMO_HOLD_WAIT") == "1"


def storyboard_capture_on() -> bool:
    """True when DEMO_CAPTURE_STORYBOARD is on. Empty stays off."""
    return env_bool("DEMO_CAPTURE_STORYBOARD", False)


def hold_scripted_wait() -> None:
    """Hold the typing beat when a capture is measuring it."""
    if hold_wait_on():
        time.sleep(0.6)


def storyboard_requested() -> bool:
    """True when stills should paint the walkthrough answers up front."""
    return storyboard_capture_on()
