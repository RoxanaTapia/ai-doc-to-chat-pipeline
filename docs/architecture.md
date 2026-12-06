# Pipeline files

## Background

Where to read the code, in the order a question follows. How the running services fit together is in [product/architecture.md](product/architecture.md).

> **Takeaway:** One file per step, under `src/ai_doc/rag/`. The Streamlit demo calls those files. It does not build the index itself.

---

## Reading order

Open these in order. Each file starts with the step it is.

| Order | File | What you see |
|-------|------|----------------|
| 1 | [`src/ai_doc/rag/ingest/pages.py`](../src/ai_doc/rag/ingest/pages.py) | Open the PDF. One block of text per page. OCR when a page has almost no text. |
| 2 | [`src/ai_doc/rag/chunking/sections.py`](../src/ai_doc/rag/chunking/sections.py) | Split each page at its section headers, then into overlapping windows. |
| 3 | [`src/ai_doc/rag/index/`](../src/ai_doc/rag/index/) | Build and load the FAISS index and the BM25 index, including the sample PDF warmed before the first question. `bm25.py` is the word index. `sample.py` is the sample NDA index. |
| 4 | [`src/ai_doc/rag/retrieve/sections.py`](../src/ai_doc/rag/retrieve/sections.py) | Read the question for a named section. `clauses.py` prefers a duration, law, or parties clause. |
| 5 | [`src/ai_doc/rag/retrieve/`](../src/ai_doc/rag/retrieve/) | One-call `retrieve()`: FAISS meaning search, BM25 word search, RRF merge, rerank, keep top k, section filter, context. Package files: `__init__.py`, `pipeline.py`, `indexes.py`, `scores.py`, `search.py`, `rerank.py`, `top_k.py`, `sections.py`, `clauses.py`, `context.py`. |
| 6 | [`src/ai_doc/rag/answer/generate.py`](../src/ai_doc/rag/answer/generate.py) | Write the answer from the retrieved pages. Hosted AI does this step. |
| 7 | [`src/ai_doc/rag/answer/checks.py`](../src/ai_doc/rag/answer/checks.py) | Answer check: enough context, or the refusal. `sources.py` is the matching page and a short quote. |

The refusal line is: "This isn't in the document, so I won't guess. Ask about something it covers."

[`apps/demo/app.py`](../apps/demo/app.py) paints the page in four short phases and calls these steps. It shows a status line between ingest, chunk, and index, and it can stop after retrieve when the pages do not cover the question.

### Demo file map

Each phase has its own folder. Every file starts with its phase and its one job.

| Folder or file | Role |
|------|------|
| [`apps/demo/app.py`](../apps/demo/app.py) | Phases A to D only, no logic |
| [`apps/demo/setup/`](../apps/demo/setup/) | Phase A: settings, session keys and defaults, sidebar |
| [`apps/demo/document/`](../apps/demo/document/) | Phase B: sample or upload, ingest, chunk, index, status line, page preview |
| [`apps/demo/question/`](../apps/demo/question/) | Phase C: question box, chips, queue |
| [`apps/demo/answer/`](../apps/demo/answer/) | Phase D front door: `answer_question`, plus flow, attempt, busy screen, developer panels |
| [`apps/demo/answer/retrieve/`](../apps/demo/answer/retrieve/) | Phase D, retrieve: `pipeline`, `resources`, `session` (demo knobs, resume, timeout wrap) |
| [`apps/demo/answer/look_up.py`](../apps/demo/answer/look_up.py) | Phase D, look-up: retrieve then generate |
| [`apps/demo/answer/generate/`](../apps/demo/answer/generate/) | Phase D, generate: answer from context, usage caps, failure copy |
| [`apps/demo/answer/cite/`](../apps/demo/answer/cite/) | Phase D, cite: save the reply and repaint, cards, sources panel, answer text, timing |
| [`apps/demo/shared/`](../apps/demo/shared/) | Ask types and runtime, page copy and chrome, API client |
| [`apps/demo/shared/theme/`](../apps/demo/shared/theme/) | Theme CSS and the ask-pending script |

In `answer/`, [`flow.py`](../apps/demo/answer/flow.py) is the short table of contents for one question. [`attempt.py`](../apps/demo/answer/attempt.py) starts or resumes the ask (`start_or_resume_attempt`). [`look_up.py`](../apps/demo/answer/look_up.py) runs retrieve then generate. Then [`retrieve/`](../apps/demo/answer/retrieve/), [`generate/`](../apps/demo/answer/generate/), and [`cite/`](../apps/demo/answer/cite/) each have their own front door.

[`src/ai_doc/api/app.py`](../src/ai_doc/api/app.py) is `POST /chat` and `GET /health`. Chat writes from context you pass. It does not search the PDF.

Settings and the prompt stay in [`configs/config.yaml`](../configs/config.yaml) and [`configs/prompts.yaml`](../configs/prompts.yaml).

Two files in `src/ai_doc/rag/` are support, not steps: `config.py` loads the settings, and `answer/providers.py` calls hosted AI for the generate step.

---

## What this page leaves as it is

The demo layout, the answers, and the API. This page is only the map.
