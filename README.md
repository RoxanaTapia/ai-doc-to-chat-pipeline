# PDF Q&A

Ask a question about a PDF and see the matching page beside the answer.

[Live pilot](https://ai-doc-pilot.roxanatapia.dev/) · [Watch the demo](https://youtu.be/MvB3kchanps) · [Read the case](https://roxanatapia.dev/cases/pdf-chat/)

## ✨ What it does

Teams need answers from contracts, policies or manuals without reading every page. They ask in plain language and see the matching page beside the answer.

<img src="docs/screenshots/readme-pilot.png" alt="The question, the answer, and the marked passage on the matching page" width="560">

## ▶️ Try it

The sample agreement is already loaded on the live pilot. Tap a starter question, open the page it came from, then ask something the file does not cover.

[Short walkthrough](docs/product/demo-script.md)

## ⚙️ How it works

```mermaid
flowchart LR
  Browser --> App
  App --> Search
  App --> Writer[Hosted AI]
```

The app searches the document first. Only the writing step calls hosted AI, and only the matching passages are sent. You see the page those passages came from. If the file doesn't cover the question, it says: "This isn't in the document, so I won't guess. Ask about something it covers."

## 🤝 How I work with AI

Coding assistants help me write and test. I review every change before it is merged, and I am the one who deploys. The hosted AI that writes answers is a separate choice. You pick which one it uses.

A reviewer can walk through this on the live pilot.

## 💻 Run it locally

```bash
git clone https://github.com/RoxanaTapia/ai-doc-to-chat-pipeline.git
cd ai-doc-to-chat-pipeline
cp .env.example .env
docker compose --env-file .env -f deploy/docker-compose.yml up --build -d
```

Put the hosted AI settings in `.env`. The comments in `.env.example` list the choices. `USE_DUMMY_GENERATOR=true` answers with a placeholder and needs no key. The app listens at [http://localhost:8501/app](http://localhost:8501/app).

On the shared pilot, a signed-in operator can upload a PDF, up to the size shown on the page. When it has answered enough questions for the hour or the day, it asks you to try again later.

## 📚 More

[Versions and help](SUPPORT.md) · [Changelog](CHANGELOG.md) · [Report a vulnerability](SECURITY.md) · [License](LICENSE)
