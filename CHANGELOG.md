# Changelog

What changed in the `ai-doc` core and the Streamlit demo. Release tags look like `v1.0.0`. What still receives fixes is in [Versions and help](SUPPORT.md).

## [Unreleased]

- Removed `from ai_doc import app` and the FastAPI app. A future HTTP API is #309.
- Each pipeline step has its own file under `src/ai_doc/rag`. The README is the visitor page. The try-it notes are `docs/try/demo-script.md`.
- Docs keep the try-it walkthrough, the sample NDA, and the client handoff. The sample PDF stays at `docs/product/sample-nda.pdf`.
- The public pilot stays on the sample NDA, warms that index before the first question, and pauses when it has answered enough for the hour or the day.
- Visitors stay on the sample unless upload is turned on. A signed-in operator can upload either way.
- Answers come from hosted AI.
- Earlier answers stay on the page, and the marked passage scrolls into view.
- Retrieval, deploy, docs, and the demo folders were tidied so each part is easier to read.

## [1.0.0] - 2026-10-28

The core is package `ai-doc` 1.0.0. The Streamlit demo lives in `apps/demo` and opens on the sample NDA, with the answer and the matching page first.

The retrieval core is an installable package. Automated tests run on every change. Public HTTPS stays with a reverse proxy in front of the app.

## [0.9.0] - 2026-08-20

Tagged release. This log starts at this tag.

[Unreleased]: https://github.com/RoxanaTapia/ai-doc-to-chat-pipeline/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/RoxanaTapia/ai-doc-to-chat-pipeline/compare/v0.9.0...v1.0.0
[0.9.0]: https://github.com/RoxanaTapia/ai-doc-to-chat-pipeline/releases/tag/v0.9.0
