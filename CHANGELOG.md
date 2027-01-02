# Changelog

What changed in the `ai-doc` core and the Streamlit demo. Release tags look like `v1.0.0`. What still receives fixes is in [Versions and help](SUPPORT.md).

## [Unreleased]

### Changed

- The engine's public API is now `ai_doc.retrieve.retrieve()` and `ai_doc.generate.generate()`. The `ai_doc.retrieve_chunks` module is removed, and `generate_answer` and `generate_answer_stream` are removed from the top-level exports.
- The demo folders are renamed from `ask/` to `question/` and from `document/` to `pdf/`.
- Retrieve and generate share one shape (#447, #448, #449). Each stage has an entry file named after it, then one file per step.
- Settings are grouped by pipeline stage, and `config.yaml` keys changed (#457, #458, #459).

## [2.0.0] - 2026-12-30

**Breaking**: the `ai_doc.rag` package level is gone (#406/#409). There is no `ai_doc.rag` compatibility package. `ai_doc.rag.prompt_template` is now `ai_doc.answer.providers.prompt`, after the prompt loader moved next to the filler.

| Old import | New import |
| --- | --- |
| `ai_doc.rag.ingest` | `ai_doc.ingest` |
| `ai_doc.rag.chunking` | `ai_doc.chunking` |
| `ai_doc.rag.index` | `ai_doc.index` |
| `ai_doc.rag.retrieve` | `ai_doc.retrieve` |
| `ai_doc.rag.answer` | `ai_doc.answer` |
| `ai_doc.rag.generation_settings` | `ai_doc.generation_settings` |
| `ai_doc.rag.prompt_template` | `ai_doc.answer.providers.prompt` |
| `ai_doc.rag.retrieval_settings` | `ai_doc.retrieval_settings` |
| `ai_doc.rag.yaml_config` | `ai_doc.yaml_config` |
| `ai_doc.rag.config` | `ai_doc.retrieval_settings`, `ai_doc.generation_settings`, and `ai_doc.yaml_config` |
| `ai_doc.rag` (`generate_answer`, `generate_answer_stream`, `resolve_llm_provider_name`) | `ai_doc` |

### Changed

- Repo tidy: demo, deploy, docs, document, tests, top-level files, and hidden config.
- Faster tests reuse one browser and one Streamlit process.
- Polish from the repo review (#408).
- Removed `from ai_doc import app` and the FastAPI app. A future HTTP API is #309.
- Each pipeline step has its own file under `src/ai_doc`. The README is the visitor page. The try-it notes are `docs/try/demo-script.md`.
- Docs keep the try-it walkthrough, the sample NDA, and the client handoff. The sample PDF stays at `docs/product/sample-nda.pdf`.
- The public pilot stays on the sample NDA, warms that index before the first question, and pauses when it has answered enough for the hour or the day.
- Visitors stay on the sample unless upload is turned on. A signed-in operator can upload either way.
- Answers come from hosted AI.
- Earlier answers stay on the page, and the marked passage scrolls into view.
- Retrieval, deploy, docs, and the demo folders were tidied so each part is easier to read.
- Local start warms the sample index with `python deploy/start/warm_start.py`.

### Fixed

- Visitor questions are kept no longer than 2 days. Logs carry no question text.
- Compose files rotate container logs (#411).

## [1.0.0] - 2026-10-28

The core is package `ai-doc` 1.0.0. The Streamlit demo lives in `apps/demo` and opens on the sample NDA, with the answer and the matching page first.

The retrieval core is an installable package. Automated tests run on every change. Public HTTPS stays with a reverse proxy in front of the app.

## [0.9.0] - 2026-08-20

Tagged release. This log starts at this tag.

[Unreleased]: https://github.com/RoxanaTapia/ai-doc-to-chat-pipeline/compare/v2.0.0...HEAD
[2.0.0]: https://github.com/RoxanaTapia/ai-doc-to-chat-pipeline/compare/v1.0.0...v2.0.0
[1.0.0]: https://github.com/RoxanaTapia/ai-doc-to-chat-pipeline/compare/v0.9.0...v1.0.0
[0.9.0]: https://github.com/RoxanaTapia/ai-doc-to-chat-pipeline/releases/tag/v0.9.0
