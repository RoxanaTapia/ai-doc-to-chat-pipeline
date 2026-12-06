# Documentation

## Background

This page is the map of the repository. The [root README](../README.md) is the product overview. Start here when you want to know where code lives, how an answer is produced, and how work ships.

> **Takeaway:** Retrieval core in `src/ai_doc`. Streamlit demo in `apps/demo`. Tunables in `configs/`. App containers in `deploy/`. A reverse proxy in front handles HTTPS for the app.

---

## Where to find what

```text
.
├── README.md          Client overview and live pilot
├── AGENTS.md          Tests, layout, and review
├── src/               Retrieval core (`ai_doc`) and the API
├── apps/demo/         Streamlit demo
├── configs/           Chunking, retrieval, and prompt tunables
├── tests/             pytest suite
├── deploy/            App image + Compose (optional API)
├── .cursor/           Coding conventions
└── docs/              You are here
      product/         Architecture, walkthrough, sample NDA
      operators/       How to run the stack, layout rules, OCR checks
      archive/         Historical eval notes (not current)
```

| Path | Open it for |
|------|-------------|
| [`apps/demo/app.py`](../apps/demo/app.py) | Upload and chat UI. It calls the pipeline |
| [`src/ai_doc/rag/ingest.py`](../src/ai_doc/rag/ingest.py) | Open the PDF, text per page, OCR when a page is almost empty |
| [`src/ai_doc/rag/chunk.py`](../src/ai_doc/rag/chunk.py) | Split at section headers |
| [`src/ai_doc/rag/index.py`](../src/ai_doc/rag/index.py) | Build and load the FAISS and BM25 index |
| [`src/ai_doc/rag/question.py`](../src/ai_doc/rag/question.py) | Read the question for a section or a clause |
| [`src/ai_doc/rag/retrieve.py`](../src/ai_doc/rag/retrieve.py) | Find the best pages. Rerank when it is on |
| [`src/ai_doc/rag/generate.py`](../src/ai_doc/rag/generate.py) | Hosted AI writes the answer |
| [`src/ai_doc/rag/citations.py`](../src/ai_doc/rag/citations.py) | Matching page and quote, or the refusal |
| [`docs/architecture.md`](architecture.md) | Code map and reading order |
| [`src/ai_doc/api/`](../src/ai_doc/api/) | Thin FastAPI `/health` and `/chat` |
| [`configs/config.yaml`](../configs/config.yaml) | Chunk size, hybrid weights, reranker |
| [`configs/prompts.yaml`](../configs/prompts.yaml) | Grounded-answer prompt |
| [`deploy/`](../deploy/) | App and model Compose. Public HTTPS sits behind an existing reverse proxy |
| [`docs/product/architecture.md`](product/architecture.md) | Request flow: reverse proxy, app, and model |
| [`docs/operators/REPO-STRUCTURE.md`](operators/REPO-STRUCTURE.md) | Extra layout rules |

---

## How an answer is produced

![Upload a PDF, split by page, search, send passages to the model, then show the best-matching page](assets/aidoc_architecture.png)

Each step keeps the answer inside the PDF you uploaded.

| Step | Technique | Why? |
|------|-----------|------|
| **Ingest** | pypdfium2, plus OCR on scanned pages | PDFs mix digital text and scans. Page numbers stay on the passage so you can check the match. |
| **Chunk** | Split at section headers | A sliding window glues neighboring clauses. Headers are the document's own boundaries. |
| **Embed** | sentence-transformers, with the app | Search by meaning without sending the file to an outside embedding API. |
| **Retrieve** | Hybrid search: FAISS + BM25, fused with RRF | Embeddings miss exact terms. Keyword search misses paraphrases. Fusion keeps both. |
| **Rerank** | Cross-encoder (`bge-reranker`) | First-stage ranking is approximate. Re-score the question and the passage together before the model sees them. |
| **Match or refuse** | Best-matching page and excerpt, or a note that the document doesn't cover the question | If the pages don't cover the question, you get that note. No evidence means no invented clause. |

Stack: pypdfium2 · FAISS · BM25 · bge-reranker · sentence-transformers · Streamlit · FastAPI · Claude (default), OpenAI, or Grok.

Two layers follow: the running services, then the Python modules that do the retrieval work.

### Runtime

The browser never talks to the index or the model directly. A reverse proxy in front terminates HTTPS. The app holds the session (PDF, chunks, FAISS) in memory. The answer model is Claude by default. OpenAI and Grok are the other choices. The setting and keys are listed once in [running the stack](operators/running.md).

```mermaid
flowchart LR
  Browser --> Proxy[Reverse proxy]
  Proxy --> App
  App --> FAISS
  App --> Model
```

```mermaid
sequenceDiagram
  participant U as Browser
  participant S as App
  participant I as In-memory index
  participant M as Model

  U->>S: Upload PDF
  S->>S: Extract, OCR if needed, chunk
  S->>I: Build FAISS + BM25
  U->>S: Ask a question
  S->>I: Hybrid search, then rerank
  S->>M: Prompt with passages
  M-->>S: Answer
  S-->>U: Answer + page excerpts
```

### Code

Streamlit owns the session. Each retrieval step has its own module under `src/ai_doc/rag/`. Tunables come from YAML.

```mermaid
flowchart TB
  App["apps/demo/app.py · UI"]
  Ingest["src/ai_doc/rag/ingest.py"]
  Chunk["src/ai_doc/rag/chunk.py"]
  Index["src/ai_doc/rag/index.py"]
  Question["src/ai_doc/rag/question.py"]
  Retrieve["src/ai_doc/rag/retrieve.py"]
  Cite["src/ai_doc/rag/citations.py"]
  Gen["src/ai_doc/rag/generate.py"]
  Cfg["configs/config.yaml"]
  Prompts["configs/prompts.yaml"]

  App --> Ingest
  App --> Chunk
  App --> Index
  App --> Question
  App --> Retrieve
  App --> Cite
  App --> Gen
  Cfg --> Index
  Cfg --> Retrieve
  Prompts --> Gen
```

| Stage | Module | Role |
|-------|--------|------|
| Ingest | `ai_doc/rag/ingest.py` | Open the PDF. Keep page numbers. OCR when a page is almost empty. |
| Chunk | `ai_doc/rag/chunk.py` | Split on section headers so clauses do not bleed. |
| Index | `ai_doc/rag/index.py` | Embed locally. Build FAISS and BM25 for this session. |
| Question | `ai_doc/rag/question.py` | Read the question for a section or a clause. |
| Retrieve | `ai_doc/rag/retrieve.py` | Hybrid search (FAISS + BM25, RRF), then rerank when it is on. |
| Check | `ai_doc/rag/citations.py` | Matching page and quote, or the refusal. |
| Generate | `ai_doc/rag/generate.py` | Write the answer from the shortlist only. |
| Show | `apps/demo/app.py` | Best-matching page and excerpt under the reply. |

The FastAPI app in `src/ai_doc/api/` exposes the same generation path as `/chat`. It does not replace the Streamlit retrieval loop.

---

## How work ships

See [AGENTS.md](../AGENTS.md) for how to run the tests, the repo layout, and review. Changes are reviewed and tested before merge.

---

## Docs in this folder

If you only want the product story, these three pages are enough:

| Page | What you get |
|------|----------------|
| [Architecture](product/architecture.md) | Reverse proxy, the app, and the model |
| [Walkthrough](product/demo-script.md) | What a live session shows, plus sample questions |
| [Sample NDA](product/sample-nda.pdf) | A ready PDF to upload |
| [Screenshots](screenshots/) | First paint, best-matching page, refusal, booking line (real Streamlit renders) |

Contributor pages:

| Page | What you get |
|------|----------------|
| [Pipeline files](architecture.md) | Reading order for each step |
| [Running the stack](operators/running.md) | Local Compose, and the app behind a reverse proxy |
| [Repo structure](operators/REPO-STRUCTURE.md) | Layout rules that are easy to break |
| [OCR testing](operators/testing-ocr.md) | How to verify scanned PDFs |
| [Board](board.md) | How Now, Next, Later, and p1 to p4 are used |
| [Goal](goal.md) | The walkthrough a reviewer can follow |
| [Archive](archive/) | Early evaluation rounds. Historical only. |

Live pilot: [ai-doc-pilot.roxanatapia.dev](https://ai-doc-pilot.roxanatapia.dev/).
