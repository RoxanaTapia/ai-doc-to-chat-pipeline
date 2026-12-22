# Client handoff

Bring Docker and a Hosted AI API key. This checklist starts the app from
[deploy/docker-compose.handoff.yml](../deploy/docker-compose.handoff.yml)
and [`.env.example`](../.env.example).

English text PDFs are in scope. A scanned page with almost no text is out of
scope for this handoff.

## Setup

1. Clone the repository and open the repo root.
2. Copy the example env file: `cp .env.example .env`
3. In `.env`, set the Hosted AI provider and its API key. Leave unused keys empty.
4. Set `DEMO_ALLOW_UPLOAD=true` so the page can take a PDF.
5. Build and start:

```bash
docker compose --env-file .env -f deploy/docker-compose.handoff.yml up --build -d
```

6. Open [http://localhost:8501/app](http://localhost:8501/app).

## Smoke check

1. Upload one English text PDF, up to the size shown on the page.
2. Ask a question the file covers. The answer should name a page from that file.
3. Ask a question the file does not cover, such as a fee the PDF never names.
   The page should refuse and should not guess.
4. Stop the stack with
   `docker compose -f deploy/docker-compose.handoff.yml down`.

## Corpus check

The automated check in `tests/engine/test_multi_pdf_handoff.py` builds a
10-PDF corpus of 400 pages and a 20-PDF corpus of 750 pages, then confirms
retrieval, citations, and refusal. Run it from the repo root after the test
install in [AGENTS.md](../AGENTS.md):

```bash
PYTHONPATH=src:apps/demo pytest tests/engine/test_multi_pdf_handoff.py -q -s
```
