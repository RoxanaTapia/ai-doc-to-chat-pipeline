# PDF Q&A

Ask questions about your PDFs and get answers with their sources.

[![Automated tests](https://github.com/RoxanaTapia/ai-doc-to-chat-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/RoxanaTapia/ai-doc-to-chat-pipeline/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/github/license/RoxanaTapia/ai-doc-to-chat-pipeline)](LICENSE)
[![Live demo](https://img.shields.io/badge/demo-live-brightgreen)](https://ai-doc-pilot.roxanatapia.dev/)

## Demo

[Live pilot](https://ai-doc-pilot.roxanatapia.dev/) · [Watch the demo](https://youtu.be/MvB3kchanps) · [Read the case](https://roxanatapia.dev/cases/pdf-chat/)

![An answer from the sample document, with the page open and the passage marked](docs/screenshots/readme-pilot.png)

On the shared pilot, visitors stay on the sample document. A signed-in operator can upload a PDF, up to the size shown on the page. When the pilot has answered enough questions for the hour or the day, it asks you to try again later or [book a short call](https://roxanatapia.dev).

## The problem

Companies keep piles of documents, such as contracts, policies, and manuals.

People need to ask a question in plain language and see where the answer came from.

If the file does not cover the question, the reply should say so.

## How it works

```mermaid
flowchart TB
  classDef data fill:#e7f2ea,stroke:#1f6b4a,color:#14261c
  classDef code fill:#eef2f8,stroke:#243044,color:#14261c
  classDef ai fill:#fde8ef,stroke:#9d174d,color:#2a1020

  subgraph sources["Where the data comes from"]
    direction TB
    Ingest["Ingest / OCR"]:::data
    Chunk["Chunk"]:::data
    Index["Index · embeddings + BM25"]:::data
    Ingest --> Chunk --> Index
  end

  Retrieve["Retrieve · FAISS + BM25 + RRF · rerank when on"]:::code
  Generate["Generate · configs/prompts.yaml"]:::ai
  Checks["Citations and checks"]:::code

  sources --> Retrieve --> Generate --> Checks
```

Green is the PDF being prepared. Ink is plain code. Pink is the hosted AI.

**Where the data comes from.** The PDF is read page by page in `src/ai_doc/rag/ingestion.py`, and a page with almost no text goes through OCR in `src/ai_doc/ocr.py`. Those pages are split at section headers in `src/ai_doc/rag/chunking.py`, embedded with the model named in `configs/config.yaml`, and stored in FAISS (`apps/demo/sample_warm.py` for the sample, `apps/demo/app.py` for an upload), with a BM25 index on the same chunks from `src/ai_doc/rag/retrieval.py`.

**Plain code and the hosted AI.** Retrieval in `src/ai_doc/rag/retrieval.py` fuses FAISS and BM25 with reciprocal rank fusion, and a reranker in that file can reorder the shortlist when it is turned on (the pilot leaves it off). Only the writing step calls a hosted AI, using the prompt in `configs/prompts.yaml` (`src/ai_doc/rag/generation.py`): Claude by default, or OpenAI or Grok, and only the retrieved passages are sent.

**How an answer is checked.** Every reply is checked in `src/ai_doc/rag/citations.py`, which keeps a page and a short quote from the retrieved text. If nothing was retrieved, the question asks for a fee, a penalty, or a duty the text does not contain, or the hosted AI returns a miss, the app shows this sentence and no quote:

> This isn't in the document, so I won't guess. Ask about something it covers.

## Repo structure

```text
src/ai_doc/rag/ingestion.py    Read the PDF, one page at a time
src/ai_doc/ocr.py              OCR when a page has almost no text
src/ai_doc/rag/chunking.py     Split pages at section headers
apps/demo/sample_warm.py       FAISS index for the sample PDF
apps/demo/app.py               FAISS index for an upload, and the Streamlit pilot
src/ai_doc/rag/retrieval.py    FAISS + BM25 + RRF, and the reranker when it is on
configs/config.yaml            Embedding model, chunk size, and retrieval settings
configs/prompts.yaml           Prompt the hosted AI follows
src/ai_doc/rag/generation.py   Send that prompt to the hosted AI
src/ai_doc/rag/citations.py    Page and quote, or the refusal sentence
src/ai_doc/api/app.py          POST /chat answers from context you pass. GET /health
tests/                         Automated tests
```

`POST /chat` does not search the PDF. Search stays in the Streamlit pilot.

## How I work

I build with AI coding agents. Every change goes through a pull request I review and merge, with automated tests you can see on every change.

Every change is one issue and one pull request I review and merge, with automated tests on every change.

Work is delivered in milestones.

## Run it yourself

```bash
git clone https://github.com/RoxanaTapia/ai-doc-to-chat-pipeline.git
cd ai-doc-to-chat-pipeline
cp .env.example .env
```

Set the provider and its key in `.env`, as named in that file. `USE_DUMMY_GENERATOR=true` answers with a placeholder and needs no key. Then:

```bash
docker compose --env-file .env -f deploy/docker-compose.yml up --build -d
```

The pilot listens at [http://localhost:8501/app](http://localhost:8501/app). With Python:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src streamlit run apps/demo/app.py
```

Install notes: [running the stack](docs/operators/running.md).

```bash
pip install pytest "ruff==0.17.2"
ruff check .
ruff format --check .
PYTHONPATH=src:apps/demo pytest tests/ -q
```

GitHub Actions runs these automated tests and Ruff on every pull request and every push to main ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)). Layout and review: [AGENTS.md](AGENTS.md). Versions: [support](SUPPORT.md). What changed: [changelog](CHANGELOG.md). Report a vulnerability: [security](SECURITY.md). Bugs and product questions: [open an issue](https://github.com/RoxanaTapia/ai-doc-to-chat-pipeline/issues).

[MIT License](LICENSE) · [How I work with AI](docs/how-we-work.md)
