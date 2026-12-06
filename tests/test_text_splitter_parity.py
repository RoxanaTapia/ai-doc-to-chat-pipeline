"""Our splitter matches the windows recorded from LangChain.

Story: step 4 of #294 replaces the text splitter. The fixture was recorded
on main, with langchain-text-splitters, before that replacement. The texts
and start indexes must stay the same, and the window rules must hold.
Steps: load the fixture, split each text with our splitter, compare, then
check coverage, length, and overlap.
Downstream: a drift here changes the sample NDA chunks and the FAISS index.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import cast

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ai_doc.rag.text_splitter import TextWindow, split_text  # noqa: E402

FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "text_splitter_parity.json"
REQUIRED_INPUTS = (
    "sample_nda_page_1",
    "sample_nda_page_2",
    "sample_nda_page_3",
    "sample_nda",
    "long_paragraphs",
    "long_words",
    "odd_whitespace",
    "unicode_de_es",
    "tiny",
)


@dataclass(frozen=True)
class RecordedWindow:
    """One window from the fixture: text plus the source index."""

    text: str
    start_index: int


@dataclass(frozen=True)
class RecordedRun:
    """One chunk size and overlap, and the windows it produced."""

    chunk_size: int
    chunk_overlap: int
    windows: list[RecordedWindow]


@dataclass(frozen=True)
class RecordedInput:
    """One source text and the runs recorded for it."""

    name: str
    text: str
    runs: list[RecordedRun]


@dataclass(frozen=True)
class SplitterFixture:
    """Windows recorded from the LangChain splitter on main."""

    recorded_from: str
    splitter: str
    inputs: list[RecordedInput]


def _require_str(value: object, label: str) -> str:
    if isinstance(value, str):
        return value
    raise TypeError(label)


def _require_int(value: object, label: str) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise TypeError(label)


def _object_dict(value: object) -> dict[str, object]:
    """Copy a JSON object into a dict[str, object]."""
    if not isinstance(value, dict):
        raise TypeError("object")
    copied: dict[str, object] = {}
    for key, item in cast(dict[object, object], value).items():
        if not isinstance(key, str):
            raise TypeError("key")
        copied[key] = item
    return copied


def _object_list(value: object) -> list[object]:
    """Copy a JSON array into a list[object]."""
    if not isinstance(value, list):
        raise TypeError("list")
    return list(cast(list[object], value))


def _json_object(path: Path) -> dict[str, object]:
    """Read a JSON object. json.loads is Any, so this is the only cast."""
    loaded: object = json.loads(path.read_text(encoding="utf-8"))  # pyright: ignore[reportAny]
    return _object_dict(loaded)


def _load_run(value: object) -> RecordedRun:
    fields = _object_dict(value)
    windows = [
        RecordedWindow(
            text=_require_str(_object_dict(entry)["text"], "text"),
            start_index=_require_int(_object_dict(entry)["start_index"], "start_index"),
        )
        for entry in _object_list(fields["windows"])
    ]
    return RecordedRun(
        chunk_size=_require_int(fields["chunk_size"], "chunk_size"),
        chunk_overlap=_require_int(fields["chunk_overlap"], "chunk_overlap"),
        windows=windows,
    )


def load_splitter_fixture() -> SplitterFixture:
    """Load the windows recorded from the LangChain splitter."""
    parsed = _json_object(FIXTURE_PATH)
    inputs = [
        RecordedInput(
            name=_require_str(_object_dict(entry)["name"], "name"),
            text=_require_str(_object_dict(entry)["text"], "text"),
            runs=[_load_run(run) for run in _object_list(_object_dict(entry)["runs"])],
        )
        for entry in _object_list(parsed["inputs"])
    ]
    return SplitterFixture(
        recorded_from=_require_str(parsed["recorded_from"], "recorded_from"),
        splitter=_require_str(parsed["splitter"], "splitter"),
        inputs=inputs,
    )


def app_window_settings() -> tuple[int, int]:
    """The chunk size and overlap from configs/config.yaml."""
    text = (PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8")
    return _config_int(text, "chunk_size"), _config_int(text, "chunk_overlap")


def _config_int(text: str, name: str) -> int:
    """Read one integer under the chunking block."""
    match = re.search(rf"(?m)^  {name}:\s*(\d+)\b", text)
    if match is None:
        raise ValueError(name)
    return int(match.group(1))


def test_splitter_fixture_covers_the_recorded_inputs() -> None:
    """The fixture names the sample NDA, the awkward texts, and both sizes.

    Story: the recording has to include more than one document shape.
    Steps: 1 load the fixture, 2 check the names, 3 check both window sizes.
    Downstream: the parity test below walks every recorded input.
    """
    # Step 1: the recording from main.
    fixture = load_splitter_fixture()
    assert fixture.recorded_from.startswith("7e74816")
    assert "langchain-text-splitters" in fixture.splitter

    # Step 2: every shape the replacement has to keep.
    names = [item.name for item in fixture.inputs]
    for required in REQUIRED_INPUTS:
        assert required in names, required
    tiny = next(item for item in fixture.inputs if item.name == "tiny")
    assert tiny.text == "Short note."
    assert "\n" not in next(item.text for item in fixture.inputs if item.name == "long_words")

    # Step 3: the app's size from config, and the small 100/20 size.
    app_size, app_overlap = app_window_settings()
    assert len(tiny.text) < app_size
    assert len(tiny.text) < 100
    for item in fixture.inputs:
        pairs = {(run.chunk_size, run.chunk_overlap) for run in item.runs}
        assert (app_size, app_overlap) in pairs
        assert (100, 20) in pairs


def _our_windows(text: str, run: RecordedRun) -> list[TextWindow]:
    return split_text(text, chunk_size=run.chunk_size, chunk_overlap=run.chunk_overlap)


def test_splitter_matches_recorded_windows() -> None:
    """Window texts and start indexes match the LangChain recording.

    Story: rebuild every recorded input and compare it to the fixture.
    Steps: 1 load the fixture, 2 split with our code, 3 compare each window.
    Downstream: chunk_pages stores these texts and start indexes.
    """
    # Step 1: windows recorded before the replacement.
    fixture = load_splitter_fixture()

    # Step 2 and 3: same text, same index, for every input and both sizes.
    for item in fixture.inputs:
        for run in item.runs:
            actual = _our_windows(item.text, run)
            label = f"{item.name} {run.chunk_size}/{run.chunk_overlap}"
            assert len(actual) == len(run.windows), label
            for index, (window, expected) in enumerate(zip(actual, run.windows, strict=True)):
                assert window.text == expected.text, f"{label} window {index} text"
                assert window.start_index == expected.start_index, (
                    f"{label} window {index} start_index"
                )


def _assert_text_is_covered(text: str, windows: list[tuple[str, int]], *, label: str) -> None:
    """Every character is in some window, except whitespace the splitter strips."""
    covered = [False] * len(text)
    for window_text, start in windows:
        assert window_text, label
        assert start >= 0, label
        assert text[start : start + len(window_text)] == window_text, label
        for offset in range(start, start + len(window_text)):
            covered[offset] = True
    for index, flag in enumerate(covered):
        if not flag:
            assert text[index].isspace(), f"{label} dropped {text[index]!r}"


def _assert_within_chunk_size(
    windows: list[tuple[str, int]],
    *,
    chunk_size: int,
    label: str,
) -> None:
    """No window is longer than chunk_size.

    The last separator is the empty string, so a piece breaks into characters
    and merges back. A single character cannot force a longer window.
    """
    for window_text, _start in windows:
        assert len(window_text) <= chunk_size, label


def _assert_overlap_within_setting(
    text: str,
    windows: list[tuple[str, int]],
    *,
    chunk_overlap: int,
    label: str,
) -> None:
    """Shared characters stay within chunk_overlap. A gap is stripped whitespace."""
    pairs = zip(windows, windows[1:], strict=False)
    for (left_text, left_start), (right_text, right_start) in pairs:
        left_end = left_start + len(left_text)
        assert right_start >= left_start, label
        if right_start < left_end:
            overlap = left_end - right_start
            assert overlap <= chunk_overlap, label
            shared = text[right_start:left_end]
            assert left_text.endswith(shared), label
            assert right_text.startswith(shared), label
            continue
        gap = text[left_end:right_start]
        assert gap == "" or gap.isspace(), label


def test_windows_keep_text_length_and_overlap() -> None:
    """No text is lost, windows fit, and overlap matches the recording.

    Story: the parity of the strings is not the whole rule. Characters may
    disappear only when the splitter strips whitespace. A window stays within
    chunk_size. Consecutive windows overlap by at most chunk_overlap, and
    only where the recorded windows overlap.
    Steps: 1 split, 2 check our windows, 3 check the recorded windows too.
    Downstream: retrieval sees the same passages it did before.
    """
    # Step 1: the same inputs the parity test splits.
    fixture = load_splitter_fixture()
    for item in fixture.inputs:
        for run in item.runs:
            label = f"{item.name} {run.chunk_size}/{run.chunk_overlap}"
            actual = _our_windows(item.text, run)
            our_pairs = [(window.text, window.start_index) for window in actual]
            recorded_pairs = [(window.text, window.start_index) for window in run.windows]
            # Step 2: our windows obey the rules.
            _assert_text_is_covered(item.text, our_pairs, label=label)
            _assert_within_chunk_size(our_pairs, chunk_size=run.chunk_size, label=label)
            _assert_overlap_within_setting(
                item.text, our_pairs, chunk_overlap=run.chunk_overlap, label=label
            )
            # Step 3: the LangChain recording obeys the same rules.
            recorded = f"recorded {label}"
            _assert_text_is_covered(item.text, recorded_pairs, label=recorded)
            _assert_within_chunk_size(recorded_pairs, chunk_size=run.chunk_size, label=recorded)
            _assert_overlap_within_setting(
                item.text,
                recorded_pairs,
                chunk_overlap=run.chunk_overlap,
                label=recorded,
            )
            assert _overlaps(our_pairs) == _overlaps(recorded_pairs), label


def _overlaps(windows: list[tuple[str, int]]) -> list[int]:
    """How many source characters each window shares with the next one."""
    shared: list[int] = []
    for (left_text, left_start), (_right_text, right_start) in zip(
        windows, windows[1:], strict=False
    ):
        left_end = left_start + len(left_text)
        shared.append(max(0, left_end - right_start))
    return shared
