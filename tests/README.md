# Tests

The folders follow the code.

| Folder | What it covers |
| --- | --- |
| `tests/engine` | The retrieval core in `src/ai_doc`: PDF reading, chunks, the index, search, and the answer |
| `tests/demo` | The Streamlit pilot in `apps/demo` |
| `tests/browser` | The pilot in a browser. Marked `browser` and `e2e` |
| `tests/quality` | Answers and sources on the sample NDA. Marked `quality` |
| `tests/fixtures` | Recorded JSON for the parity checks. These scripts are not tests |
| `tests/support` | Helpers the tests share. Pytest imports them through `pythonpath` |

Tests that load MiniLM or build a real FAISS index are marked `slow`. The embedding model and the sample index load once per session.

From the repo root, with the dependencies in `requirements.txt` and pytest installed.

Fast run, without the browser and without the model:

```bash
pytest tests/ -q -m "not browser and not slow"
```

Full run. This is what CI runs, including the browser tests:

```bash
pytest tests/ -q
```

Browser only:

```bash
pytest tests/ -q -m browser
```

Sample-document checks only:

```bash
pytest tests/ -q -m quality
```

The browser group needs Playwright and Chromium. A browser test skips when Playwright is missing.
