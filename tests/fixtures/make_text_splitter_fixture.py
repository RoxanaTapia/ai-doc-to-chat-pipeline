"""Record splitter windows from langchain-text-splitters.

Story: step 4 of #294 replaces the text splitter. This script writes the
windows that langchain-text-splitters 1.2.0 produced on main, before that
replacement, so the parity test can prove the texts and start indexes
did not change.
Steps: build several texts, split each one with the LangChain splitter at
the app's chunk settings and at 100/20, write JSON.
Downstream: tests/test_text_splitter_parity.py loads the fixture. It does
not import this script.

This is a one-off recorder. It is not a test, and CI does not run it.
The repository no longer depends on LangChain. Install the splitter in a
throwaway environment, run this once, and commit the JSON.

    python -m venv /tmp/splitter-record
    /tmp/splitter-record/bin/pip install 'langchain-text-splitters==1.2.0' pymupdf
    /tmp/splitter-record/bin/python tests/fixtures/make_text_splitter_fixture.py
"""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
from typing import cast

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PDF_PATH = PROJECT_ROOT / "docs" / "product" / "sample-nda.pdf"
OUTPUT_PATH = PROJECT_ROOT / "tests" / "fixtures" / "text_splitter_parity.json"
RECORDED_FROM = "7e74816fb55eade5abf5d4e10a274bdf858aae81"
APP_CHUNK_SIZE = 1000
APP_CHUNK_OVERLAP = 200
SMALL_CHUNK_SIZE = 100
SMALL_CHUNK_OVERLAP = 20


def long_paragraphs() -> str:
    """Four paragraphs, each longer than the app chunk size, with no line breaks."""
    sentence = (
        "The receiving party shall hold every trade secret in strict confidence "
        "and shall not disclose it to any third party without prior written consent. "
    )
    paragraph = (sentence * 12).strip()
    return "\n\n".join([paragraph, paragraph, paragraph, paragraph])


def long_words() -> str:
    """No newlines. One token is far longer than either chunk size."""
    huge = "Supercalifragilistic" * 40
    medium = "delta" * 30
    return " ".join(["alpha", "beta", huge, "gamma", medium] * 6)


def odd_whitespace() -> str:
    """Blank lines, tabs, and repeated spaces between short clauses."""
    block = (
        "\n\n\n   \t\n\n"
        "Clause one.   \t  The parties agree to hold the notes.\n\n\n\n"
        "   \n\n"
        "Clause two.\t\tSee the annex before noon.\n"
        "\n\n\n"
        "   trailing spaces stay until the window strips them.   \n\n\n"
        "\t\t\n"
    )
    return block * 8


def unicode_text() -> str:
    """Spanish and German sentences, with accents, long enough to split."""
    paragraph = (
        "El acuerdo de confidencialidad se rige por la ley española. "
        "La sede es Madrid, y la duración es de tres años. "
        "¿Cuál es la pena? El documento no fija una cantidad. "
        "Año, niño, y corazón aparecen en la cláusula.\n\n"
        "Die Vertragsparteien vereinbaren, Geschäftsgeheimnisse zu schützen. "
        "Größe, Übung, und Straße bleiben unverändert. "
        "Der Empfänger muß die Informationen für fünf Jahre geheim halten. "
        "Übergröße und Weißraum: ä ö ü Ä Ö Ü ß ñ á é í ó ú ü ¡ ¿.\n\n"
    )
    return paragraph * 8


def _as_str(value: object) -> str:
    if isinstance(value, str):
        return value
    raise TypeError("text")


def _as_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("start_index")
    return value


def _pdf_page_text(page: object) -> str:
    """Read one page as text. Other get_text modes are ignored."""
    get_text = getattr(page, "get_text", None)
    if not callable(get_text):
        return ""
    raw = get_text("text")
    if isinstance(raw, str):
        return raw
    return ""


def sample_nda_pages() -> list[str]:
    """Page texts the same way ingest reads them when OCR is off."""
    document = pymupdf.open(PDF_PATH)
    pages: list[str] = []
    try:
        for page in document:
            pages.append(_pdf_page_text(page))
    finally:
        document.close()
    return pages


def input_texts() -> list[tuple[str, str]]:
    """The texts the parity fixture records, in a stable order."""
    pages = sample_nda_pages()
    named = [(f"sample_nda_page_{index}", page) for index, page in enumerate(pages, start=1)]
    named.append(("sample_nda", "\n\n".join(pages)))
    named.extend(
        [
            ("long_paragraphs", long_paragraphs()),
            ("long_words", long_words()),
            ("odd_whitespace", odd_whitespace()),
            ("unicode_de_es", unicode_text()),
            ("tiny", "Short note."),
        ]
    )
    return named


def _load_attr(module_name: str, attr: str) -> object:
    """Import one attribute. The package is not a project dependency."""
    import importlib

    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        message = (
            "langchain-text-splitters is not installed. "
            + "This recorder is a one-off and is not part of CI. "
            + "See the module docstring for a throwaway environment."
        )
        raise RuntimeError(message) from exc
    loaded: object = getattr(module, attr)  # pyright: ignore[reportAny]
    return loaded


def _call(func: object, *args: object, **kwargs: object) -> object:
    if not callable(func):
        raise TypeError("not callable")
    return func(*args, **kwargs)


def _recorded_windows(text: str, *, chunk_size: int, chunk_overlap: int) -> list[dict[str, object]]:
    """One LangChain run: window text and start_index, nothing else."""
    document_type = _load_attr("langchain_core.documents", "Document")
    splitter_type = _load_attr("langchain_text_splitters", "RecursiveCharacterTextSplitter")
    splitter = _call(
        splitter_type,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True,
    )
    document = _call(document_type, page_content=text, metadata={"name": "text"})
    documents = _call(getattr(splitter, "split_documents", None), [document])
    windows: list[dict[str, object]] = []
    for item in _as_object_list(documents):
        windows.append(_window_fields(item))
    return windows


def _as_object_list(value: object) -> list[object]:
    if not isinstance(value, list):
        raise TypeError("documents")
    return cast(list[object], value)


def _window_fields(document: object) -> dict[str, object]:
    content: object = getattr(document, "page_content", None)
    metadata: object = getattr(document, "metadata", None)
    if not isinstance(metadata, dict):
        raise TypeError("metadata")
    getter = metadata.get  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    got = getter("start_index")  # pyright: ignore[reportUnknownVariableType]
    return {"text": _as_str(content), "start_index": _as_int(cast(object, got))}


def main() -> None:
    """Split each text with LangChain and write texts plus start indexes."""
    # Step 1: the app's window size, then a smaller one. The import happens on first use.
    settings = (
        (APP_CHUNK_SIZE, APP_CHUNK_OVERLAP),
        (SMALL_CHUNK_SIZE, SMALL_CHUNK_OVERLAP),
    )
    recorded_inputs: list[dict[str, object]] = []
    for name, text in input_texts():
        runs: list[dict[str, object]] = []
        for chunk_size, chunk_overlap in settings:
            windows = _recorded_windows(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            runs.append(
                {
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                    "windows": windows,
                }
            )
            print(f"{name} {chunk_size}/{chunk_overlap}: {len(windows)} windows")
        recorded_inputs.append({"name": name, "text": text, "runs": runs})

    fixture: dict[str, object] = {
        "recorded_from": RECORDED_FROM,
        "splitter": f"langchain-text-splitters {version('langchain-text-splitters')}",
        "document_type": f"langchain-core {version('langchain-core')}",
        "separators": ["\n\n", "\n", " ", ""],
        "inputs": recorded_inputs,
    }
    payload = json.dumps(fixture, indent=2, ensure_ascii=False) + "\n"
    written = OUTPUT_PATH.write_text(payload, encoding="utf-8")
    print(f"Wrote {len(recorded_inputs)} inputs ({written} bytes) to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
