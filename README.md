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

## Settings map

Order: index, find, rank, narrow, generate, sources.

| Group | Settings | Used by |
| --- | --- | --- |
| index | `chunk_size`, `chunk_overlap`, `split_on_legal_headers`, `embedding_model` | `apps/demo/pdf/make_searchable.py`, `apps/demo/pdf/load_sample.py`, `src/ai_doc/index/sample.py` |
| find | `strategy`, `fetch_k`, `bm25_fetch_k`, `early_page_max`, `rrf_k`, `dense_weight`, `bm25_weight` | `src/ai_doc/retrieve/find.py` |
| rank | `top_k`, `max_chunks_per_page`, `dedupe`, `section_boost`, `reranker` | `src/ai_doc/retrieve/rank.py` |
| narrow | `hard_filter`, `min_chunks` | `src/ai_doc/retrieve/narrow.py` |
| generate | `context_guard`, `provider`, `anthropic_model`, `openai_model`, `xai_model`, `max_new_tokens`, `temperature`, `top_p`, `do_sample`, `timeout_seconds` | `apps/demo/question/generate.py`, `apps/demo/question/handle.py`, `src/ai_doc/generate/providers/` |
| sources | `display_max`, `preview_chars` | `apps/demo/tour/chat/save_reply.py` |

In the demo, two session picks override the config: strategy, and the reranker on or off.

## 🧩 The problem

Teams need answers from contracts, policies or manuals without reading every page.

They ask in plain language and see the matching page beside the answer.

## 🗂️ Repo structure

| Folder | What it holds |
| --- | --- |
| [src/](src/) | Retrieval core: ingest, chunking, index, retrieve, generate |
| [apps/demo/](apps/demo/) | Streamlit pilot |
| [configs/](configs/) | Search settings and the prompt |
| [deploy/](deploy/) | App image and Compose |
| [docs/](docs/) | Try-it notes, sample NDA, and handoff |
| [scripts/](scripts/) | Rebuilds the sample NDA PDF |
| [tests/](tests/) | Automated tests |
| [vendor/](vendor/) | Shared header, theme, icons, and fonts |

What those files do, and how to adapt the prompt, is in [configs/README.md](configs/README.md).

Under the hood: embeddings use the model named in `configs/config.yaml`. The pilot leaves the reranker off. The demo calls the engine in-process.

## 🔀 Two pipelines

Three layers:

- Demo UI: `apps/demo/tour/` paints the five screens and queues the question, and `apps/demo/pdf/` shows the PDF and makes it searchable.
- Demo question layer: `apps/demo/question/` opens the attempt, then retrieves and generates.
- Engine: `src/ai_doc` runs ingest, chunking, index, retrieve, and generate. It does not import Streamlit.

Indexing:

- `apps/demo/pdf/pdf_panel.py` `render_document()` makes the PDF searchable. That path calls `build_index` in `src/ai_doc/build_index.py`.
- `build_index` runs ingest, chunking, then index, and returns the chunks and the FAISS store.

Query:

- `apps/demo/question/handle.py` `handle_question()` calls `question/retrieve.py` `retrieve()`, then `question/generate.py` `generate()`.
- Demo `retrieve` reuses a saved search or calls engine `retrieve` in `src/ai_doc/retrieve` within the time limit.
- Demo `generate` applies the context guard and the usage cap, then calls engine `generate` in `src/ai_doc/generate`.

Call diagram, from the page entry to retrieve and generate. Paths are relative to `apps/demo/` unless they start with `src/`.

```mermaid
flowchart TD
  main["app.py main()"]

  subgraph demoUi ["Demo UI"]
    tour["tour/flow.py render_guided_demo()"]
    pane["tour/chat/chat.py _live_chat_pane()"]
    lookup["tour/chat/answer_queued.py run_lookup()"]
    panel["pdf/pdf_panel.py render_document()"]
  end

  subgraph questionLayer ["Demo question layer"]
    handle["question/handle.py handle_question()"]
    demoRetrieve["question/retrieve.py retrieve()"]
    demoGenerate["question/generate.py generate()"]
  end

  subgraph engine ["Engine"]
    build["src/ai_doc/build_index.py build_index()"]
    engineRetrieve["src/ai_doc/retrieve retrieve()"]
    engineGenerate["src/ai_doc/generate generate()"]
  end

  main --> tour
  tour --> pane
  pane --> lookup
  lookup --> panel
  panel --> build
  lookup --> handle
  handle --> demoRetrieve
  demoRetrieve --> engineRetrieve
  handle --> demoGenerate
  demoGenerate --> engineGenerate
```

Retrieve and generate share one shape. Each package has an entry file named after the stage. That file reads like a table of contents. Each step has its own file, with a small public interface and underscore helpers.

| | Retrieve | Generate |
| --- | --- | --- |
| Entry | `retrieve.py` `retrieve()` | `generate.py` `generate()` |
| Steps | `find.py` `find_candidates()`, then `rank.py` `rank()`, then `narrow.py` `narrow_to_section()`, then `context.py` `build_context()` | `generate()` checks the inputs, uses the sample stub when it is on, then streams from the provider |
| Also in the package | `results.py` holds `Retrieval`, `RetrievalFailed`, and `SearchIndexes` | `prompt.py`, `checks.py`, `sources.py`, and `providers/` |
| Package exports | `retrieve`, `Retrieval`, `RetrievalFailed`, `SearchIndexes` | `generate` |

`find.py` also exports `normalize_scores`, because rank uses it. `narrow.py` also exports the section helpers that rank and generate's sources use. Hosted providers fill the prompt from `prompt.py`. The demo reads `checks.py` before generate and `sources.py` after the answer. `providers/` keeps one file per hosted AI, plus the dummy placeholder.

```mermaid
flowchart LR
  subgraph retrieveStage ["Retrieve"]
    retrieveEntry["retrieve.py retrieve()"]
    findStep["find.py find_candidates()"]
    rankStep["rank.py rank()"]
    narrowStep["narrow.py narrow_to_section()"]
    contextStep["context.py build_context()"]
    retrieveEntry --> findStep --> rankStep --> narrowStep --> contextStep
  end

  subgraph generateStage ["Generate"]
    generateEntry["generate.py generate()"]
    checkInputs["check the inputs"]
    sampleStub["sample stub, when on"]
    streamProviders["stream from providers/"]
    promptFile["prompt.py"]
    providersDir["providers/"]
    generateEntry --> checkInputs --> sampleStub --> streamProviders
    promptFile --> providersDir
  end
```

## 🛠️ How I work

Each change is its own issue and pull request that I review and merge, with automated tests on every change. Work is delivered in milestones, with a handover guide.

### 🌱 My principles

- Plain code where it's enough, AI only where it adds value.
- Every answer is traceable to the document, or it says it doesn't know.
- One issue, one pull request, automated tests on every change, and I review and merge.
- Only the matching passages go to hosted AI. Questions are kept for 2 days. Hosted AI is used only with the client's OK.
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
python deploy/start/warm_start.py
```

On the shared pilot, a signed-in operator can upload a PDF, up to the size shown on the page. When it has answered enough questions for the hour or the day, it asks you to try again later.

[Try it](docs/try/demo-script.md) · [Docs](docs/README.md) · [Versions and help](SUPPORT.md) · [Changelog](CHANGELOG.md) · [Report a vulnerability](SECURITY.md) · [License](LICENSE)
