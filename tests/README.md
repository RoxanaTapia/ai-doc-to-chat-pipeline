# Tests

The folders follow the code.

| Folder | What it covers |
| --- | --- |
| `tests/engine` | The retrieval core in `src/ai_doc`: PDF reading, chunks, the index, search, and the answer |
| `tests/demo` | The Streamlit pilot in `apps/demo` |
| `tests/api` | `GET /health` and `POST /chat` |
| `tests/browser` | The pilot in a browser. Marked `e2e` |
| `tests/quality` | Answers and sources on the sample NDA. Marked `quality` |
| `tests/fixtures` | Recorded JSON for the parity checks. These scripts are not tests |
| `tests/support` | Helpers the tests share. Pytest imports them through `pythonpath` |

From the repo root, with the dependencies in `requirements.txt` and pytest installed:

```bash
pytest tests/ -q
```

That runs every test. The browser group needs Playwright and Chromium. A browser test skips when Playwright is missing.

Fast run, without the browser:

```bash
pytest tests/ -q -m "not e2e"
```

Browser only:

```bash
pytest tests/ -q -m e2e
```

Sample-document checks only:

```bash
pytest tests/ -q -m quality
```
