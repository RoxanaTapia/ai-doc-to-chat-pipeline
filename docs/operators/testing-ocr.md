# Testing OCR

> **For clients:** scanned pages are handled automatically in the Docker pilot. This page is for contributors verifying that path.

## Background

For contributors verifying scanned-PDF support. Two levels: fast unit tests (no Tesseract binary) and an integration check on the local Docker stack.

> **Takeaway:** Unit tests run anywhere. Integration needs a truly image-based PDF; the sample NDA will not trigger OCR.

---

## 🧪 Unit tests (no Tesseract needed)

All external OCR dependencies are mocked. Coverage targets the OCR helpers in `src/ai_doc/rag/ingest/pages.py`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pytest pillow

pytest tests/engine/test_ocr.py -v
```

Expected: **13 passed**.

| Test | What it checks |
|------|----------------|
| `test_empty_string_is_scanned` | Empty text is a scanned page |
| `test_whitespace_only_is_scanned` | Whitespace only is a scanned page |
| `test_none_treated_as_empty` | `None` is treated as empty text |
| `test_text_below_threshold_is_scanned` | Fewer than 50 characters is a scanned page |
| `test_text_at_boundary_is_not_scanned` | 50 characters is not a scanned page |
| `test_normal_paragraph_is_not_scanned` | A normal paragraph is not a scanned page |
| `test_leading_trailing_whitespace_ignored` | Spaces around short text stay under the threshold |
| `test_returns_stripped_text_and_no_error_on_success` | A good read returns stripped text and no error |
| `test_returns_empty_string_and_no_error_on_blank_page` | A blank OCR result returns empty text and no error |
| `test_returns_error_message_when_pytesseract_import_fails` | A missing pytesseract import returns a friendly error |
| `test_returns_error_message_on_runtime_error` | A missing Tesseract binary returns a friendly error |
| `test_returns_error_message_on_os_error` | An OS error while reading the image returns a friendly error |
| `test_returns_error_message_on_value_error` | An unsupported image mode returns a friendly error |

---

## 🐳 Integration test (local Docker + scanned PDF)

### Prerequisites

- Docker and Docker Compose
- Tesseract already in the image (`tesseract-ocr` in `deploy/Dockerfile`)
- A **genuinely scanned PDF** (image pages, no selectable text)

### Create a scanned test PDF

On iPhone: photograph a printed page → Files → **Create PDF** → AirDrop to Mac.

On Mac: open an image in Preview → **File → Export as PDF**.

Do **not** use [`product/sample-nda.pdf`](../product/sample-nda.pdf). It is a digital PDF with extractable text, so OCR will not run.

### Steps

```mermaid
flowchart TD
  A[Configure .env for developer mode] --> B[Start the app]
  B --> C[Open localhost:8501/app]
  C --> D[Enable OCR in sidebar]
  D --> E[Upload scanned PDF]
  E --> F[Confirm OCR banner + ask a question]
```

1. **Configure `.env` for developer mode** so the OCR diagnostics sidebar is visible:

   ```bash
   cp .env.example .env
   # Add:
   APP_ALLOW_DEV_TOGGLE=true
   APP_PRESENTATION_MODE=developer
   USE_DUMMY_GENERATOR=false
   LLM_PROVIDER=anthropic
   ANTHROPIC_API_KEY=your-key
   ```

   `USE_DUMMY_GENERATOR=true` with `LLM_PROVIDER` left empty is enough when you only need the OCR banners and not a real answer. The three answer models are listed in [running.md](running.md).

2. **Start the app**:

   ```bash
   docker compose --env-file .env -f deploy/docker-compose.yml up --build -d
   ```

3. Open [http://localhost:8501/app](http://localhost:8501/app).

4. Enable developer mode in the sidebar.

5. Confirm OCR is on: Advanced Options → “Enable OCR”.

6. Upload your scanned PDF.

7. Check for OCR indicators:
   - Orange warning: `"OCR used on N page(s)…"`
   - Developer caption with scanned / applied / unresolved counts

8. Ask a question about content on the scanned page.

### Passing look

```text
Scanned PDF uploaded and indexed without crash
OCR warning banner appears
Developer diagnostics show scanned_pages_detected > 0, OCR applied > 0
The answer shows the correct page
```

### Failure modes

| Symptom | Cause | Fix |
|---------|-------|-----|
| No OCR warning, no answer | PDF has selectable text | Use a true image-based PDF |
| `"OCR dependencies not installed"` | Missing Python OCR deps in image | `docker compose -f deploy/docker-compose.yml build --no-cache app` |
| `"OCR failed on page: …"` | Tesseract binary absent | Check `deploy/Dockerfile` installs `tesseract-ocr` |
| Answer is gibberish | Low scan quality | Cleaner scan; OCR depends on DPI and contrast |

OCR needs the Docker image (Tesseract is installed there). Local venv without system Tesseract will not OCR scanned pages.
