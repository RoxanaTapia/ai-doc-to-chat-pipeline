# Pipeline files

## Background

Where to read the code, in the order a question follows. How the running services fit together is in [product/architecture.md](product/architecture.md).

> **Takeaway:** One file per step, under `src/ai_doc/rag/`. The Streamlit demo calls those files. It does not build the index itself.

---

## Reading order

Open these in order. Each file starts with the step it is.

| Order | File | What you see |
|-------|------|----------------|
| 1 | [`src/ai_doc/rag/ingest.py`](../src/ai_doc/rag/ingest.py) | Open the PDF. One block of text per page. OCR when a page has almost no text. |
| 2 | [`src/ai_doc/rag/chunk.py`](../src/ai_doc/rag/chunk.py) | Split each page at its section headers, then into overlapping windows. |
| 3 | [`src/ai_doc/rag/index.py`](../src/ai_doc/rag/index.py) | Build and load the FAISS index and the BM25 index, including the sample PDF warmed before the first question. |
| 4 | [`src/ai_doc/rag/question.py`](../src/ai_doc/rag/question.py) | Read the question for a named section or a clause the search should prefer. |
| 5 | [`src/ai_doc/rag/retrieve.py`](../src/ai_doc/rag/retrieve.py) | Find the best pages with FAISS and BM25, then rerank when it is on. |
| 6 | [`src/ai_doc/rag/generate.py`](../src/ai_doc/rag/generate.py) | Write the answer from the retrieved pages. Hosted AI does this step. |
| 7 | [`src/ai_doc/rag/citations.py`](../src/ai_doc/rag/citations.py) | Answer check: the matching page and a short quote, or the refusal. |

The refusal line is: "This isn't in the document, so I won't guess. Ask about something it covers."

[`apps/demo/app.py`](../apps/demo/app.py) paints the page in four short phases and calls these steps. It shows a status line between ingest, chunk, and index, and it can stop after retrieve when the pages do not cover the question.

### Demo file map

| File | Role |
|------|------|
| [`apps/demo/app.py`](../apps/demo/app.py) | Phases A to D only |
| [`apps/demo/document_flow.py`](../apps/demo/document_flow.py) | Sample or upload: ingest, chunk, index |
| [`apps/demo/ask_form.py`](../apps/demo/ask_form.py) | Question box, chips, queue |
| [`apps/demo/ask_flow.py`](../apps/demo/ask_flow.py) | Ask orchestration and busy UI |
| [`apps/demo/retrieve_step.py`](../apps/demo/retrieve_step.py) | Retrieve (and resume) ranked chunks |
| [`apps/demo/generate_step.py`](../apps/demo/generate_step.py) | Context guard, usage cap, generate |
| [`apps/demo/answer_cards.py`](../apps/demo/answer_cards.py) | Finished cards and cite paint |
| [`apps/demo/ask_models.py`](../apps/demo/ask_models.py) | Shared ask types and timing |

[`src/ai_doc/api/app.py`](../src/ai_doc/api/app.py) is `POST /chat` and `GET /health`. Chat writes from context you pass. It does not search the PDF.

Settings and the prompt stay in [`configs/config.yaml`](../configs/config.yaml) and [`configs/prompts.yaml`](../configs/prompts.yaml).

Two files in `src/ai_doc/rag/` are support, not steps: `config.py` loads the settings, and `providers.py` calls hosted AI for the generate step.

---

## What this page leaves as it is

The demo layout, the answers, and the API. This page is only the map.
