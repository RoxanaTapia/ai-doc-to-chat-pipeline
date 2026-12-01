# PDF Q&A

Ask a question about a PDF and see the matching page beside the answer.

[Live pilot](https://ai-doc-pilot.roxanatapia.dev/) · [Watch the demo](https://youtu.be/MvB3kchanps) · [Read the case](https://roxanatapia.dev/cases/pdf-chat/)

<img src="docs/screenshots/readme-pilot.png" alt="The question, the answer, and the marked passage on the matching page" width="560">

```mermaid
flowchart LR
  classDef data fill:#e7f6ee,stroke:#2f6f4e,color:#163024
  classDef code fill:#eef3fb,stroke:#3d5278,color:#1b2433
  classDef ai fill:#fde8f0,stroke:#9d174d,color:#3a1024
  classDef done fill:#fbf6ee,stroke:#8a6840,color:#2c2418

  subgraph from ["Where the data comes from"]
    direction LR
    PDF["📄 PDF"]:::data --> Prep["📖 Read and prepare"]:::data
  end

  subgraph middle ["Plain code and hosted AI"]
    direction LR
    Find["🔎 Find the best pages<br/>FAISS + BM25"]:::code --> Write["✍️ Hosted AI writes the answer"]:::ai
  end

  subgraph checked ["How every answer is checked"]
    Done["✅ Matching page, or not in the document"]:::done
  end

  from --> middle --> checked
```

- The PDF is read page by page and split at section headers.
- Search finds the best-matching pages in plain code. Only the writing step calls hosted AI, and only those pages are sent.
- You see the matching page and a short quote. If the file doesn't cover the question, it says: "This isn't in the document, so I won't guess. Ask about something it covers."

## The problem

Teams need answers from contracts, policies or manuals without reading every page.

They ask in plain language and see the matching page beside the answer.

## Repo structure

```text
src/ai_doc/
├── ocr.py                 OCR when a page has almost no text
└── rag/
    ├── ingestion.py       Read the PDF, page by page
    ├── chunking.py        Split at section headers
    ├── retrieval.py       FAISS + BM25, fused with RRF. Rerank when on
    ├── generation.py      The writing step
    └── citations.py       Matching page and quote, or the refusal
apps/demo/
├── sample_warm.py         FAISS index for the sample PDF
└── app.py                 Streamlit pilot, and the index for an upload
configs/
├── config.yaml            Embedding model and retrieval settings
└── prompts.yaml           Prompt the hosted AI follows
src/ai_doc/api/app.py      POST /chat from context you pass. GET /health
tests/                     Automated tests
```

Under the hood: embeddings use the model named in `configs/config.yaml`. The pilot leaves the reranker off. `POST /chat` does not search the PDF.

## How I work

Each change is its own issue and pull request that I review and merge, with automated tests on every change. Work is delivered in milestones, with a handover guide.

### My principles

- Plain code where it's enough, AI only where it adds value.
- Every answer is traceable to the document, or it says it doesn't know.
- One issue, one pull request, automated tests on every change, and I review and merge.
- Client data stays private, and hosted AI is used only with the client's OK.
- You get code you can run yourself, with docs for your team and your developers.

## Run it yourself

```bash
git clone https://github.com/RoxanaTapia/ai-doc-to-chat-pipeline.git
cd ai-doc-to-chat-pipeline
cp .env.example .env
```

Set the provider and its key in `.env`. Claude is the default. OpenAI and Grok are the other choices. `USE_DUMMY_GENERATOR=true` answers with a placeholder and needs no key.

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

On the shared pilot, a signed-in operator can upload a PDF, up to the size shown on the page. When it has answered enough questions for the hour or the day, it asks you to try again later.

[Running the stack](docs/operators/running.md) · [Automated tests](AGENTS.md) · [License](LICENSE) · [Support](SUPPORT.md) · [Changelog](CHANGELOG.md) · [Security](SECURITY.md) · [How I work with AI](docs/how-we-work.md)
