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
    PDF["📄 PDF"]:::data --> Prep["📖 Ingest, then chunk"]:::data
  end

  subgraph middle ["Plain code and hosted AI"]
    direction LR
    Find["🔎 Index and retrieve<br/>FAISS + BM25"]:::code --> Write["✍️ Generate with hosted AI"]:::ai
  end

  subgraph checked ["How every answer is checked"]
    Done["✅ Page and quote, or the refusal"]:::done
  end

  from --> middle --> checked
```

- The PDF is read page by page and split at section headers.
- Search finds the best-matching pages in plain code. Only the writing step calls hosted AI, and only those pages are sent.
- You see the matching page and a short quote. If the file doesn't cover the question, it says: "This isn't in the document, so I won't guess. Ask about something it covers."

## 🧩 The problem

Teams need answers from contracts, policies or manuals without reading every page.

They ask in plain language and see the matching page beside the answer.

## 🗂️ Repo structure

```text
src/ai_doc/rag/
├── ingest/                PDF to page text
│   ├── pdfium.py
│   └── pages.py
├── chunking/              Page text to chunks
│   ├── chunk.py
│   ├── sections.py
│   └── windows.py
├── index/                 Chunks to searchable indexes
│   ├── embeddings.py
│   ├── faiss_store.py
│   ├── bm25.py
│   └── sample.py
├── retrieve/              Question to ranked chunks and context
│   ├── search.py          Meaning search, BM25, and RRF
│   ├── sections.py        Section filters
│   ├── clauses.py         Clause and parties preference
│   └── context.py         Context string and dedupe
└── answer/                Context to a checked, cited answer
    ├── generate.py
    ├── checks.py          Refusal and sufficiency
    ├── sources.py         Source cards
    └── providers/         One file per hosted model
apps/demo/app.py           Streamlit pilot. It calls these steps
configs/
├── config.yaml            Embedding model and retrieval settings
└── prompts.yaml           Prompt the hosted AI follows
tests/                     Automated tests
```

What those files do, and how to adapt the prompt, is in [configs/README.md](configs/README.md).

Under the hood: embeddings use the model named in `configs/config.yaml`. The pilot leaves the reranker off. The demo calls the engine in-process.

## 🛠️ How I work

Each change is its own issue and pull request that I review and merge, with automated tests on every change. Work is delivered in milestones, with a handover guide.

### 🌱 My principles

- Plain code where it's enough, AI only where it adds value.
- Every answer is traceable to the document, or it says it doesn't know.
- One issue, one pull request, automated tests on every change, and I review and merge.
- Client data stays private, and hosted AI is used only with the client's OK.
- You get code you can run yourself, with docs for your team and your developers.
- Coding assistants help me write and test. I review every change before it is merged, and I am the one who deploys.

## ▶️ Run it yourself

```bash
git clone https://github.com/RoxanaTapia/ai-doc-to-chat-pipeline.git
cd ai-doc-to-chat-pipeline
cp .env.example .env
```

Set hosted AI in `.env`. The comments in `.env.example` list the choices. `USE_DUMMY_GENERATOR=true` answers with a placeholder and needs no key.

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

[Try it](docs/try/demo-script.md) · [Docs](docs/README.md) · [Versions and help](SUPPORT.md) · [Changelog](CHANGELOG.md) · [Report a vulnerability](SECURITY.md) · [License](LICENSE)
