# Project guide

## What we're building

This repository answers a question from a PDF and shows the best-matching page. The Streamlit demo in `apps/demo` is the pilot. The core in `src/ai_doc` reads the file, searches it, and writes the answer. The visitor page is [README.md](README.md). The try-it walkthrough is in [docs/try/](docs/try/). The docs map is [docs/](docs/).

## How a change happens

1. **One issue.** The issue is the request. Use the card in [.github/ISSUE_TEMPLATE/card.md](.github/ISSUE_TEMPLATE/card.md). The title starts with one emoji code, then a plain outcome. There is no ticket id in the title. The six codes are ✨ feature, 🐛 fix, 🧹 cleanup, 📄 docs, 🛠️ infra or ops, and 🎯 for a Goal issue only. The body starts with `🎯 Goal: #` and the goal number, or `🎯 Goal: No parent`. Then Why, What (say what is out of scope; one issue is one pull request), Done when (checkboxes, and the last one says the work ships in one pull request and merge waits for Roxana), Links, and a collapsed Notes block.
2. **Labels.** When the work happens is Now, Next, or Later. Order inside that is p1, p2, or p3. There is no Stage field, and there is no p4. A Goal that groups cards uses the Epic label.
3. **One branch.** The branch name is plain words, such as `agent-docs`. This work stays on that branch.
4. **One pull request.** The title is a plain sentence, with no emoji and no `type(scope)` prefix. The body follows [.github/pull_request_template.md](.github/pull_request_template.md). It starts with `Closes #N · Part of #goal`, or `Refs #N` when the pull request does not finish the issue, then a one-sentence summary, then 🎯 Why, 🛠️ What changed, ⚠️ Behavior, 🚀 Deploy notes, ✅ Checks, and ⏭️ Later. Roxana reviews and merges.
5. **Automated tests on every change.** GitHub Actions runs the commands in [Tests](#tests) on every pull request. Run them before the pull request is ready.

One issue, one branch, one pull request.

## Where things are

| Path | What it is |
|---|---|
| [README.md](README.md) | What the pilot is, written to you |
| [src/ai_doc/](src/ai_doc/) | Retrieval core, grouped by stage: ingest, chunking, index, retrieve, generate |
| [src/ai_doc/retrieve/](src/ai_doc/retrieve/) | Retrieve stage: `retrieve.py`, then `find.py`, `rank.py`, `narrow.py`, `context.py`, `results.py` |
| [src/ai_doc/generate/](src/ai_doc/generate/) | Generate stage: `generate.py`, then `prompt.py`, `checks.py`, `sources.py`, `providers/` |
| [apps/demo/](apps/demo/) | Streamlit demo, the reference client. Layout notes are in [apps/demo/README.md](apps/demo/README.md) |
| [configs/](configs/) | Index, find, rank, narrow, generate, sources, and the prompt |
| [tests/](tests/) | Automated tests |
| [deploy/](deploy/) | App image, Compose, first paint, operator mark, and warm start |
| [docs/](docs/) | Docs map, grouped by reader |
| [docs/try/](docs/try/) | Try-it walkthrough |
| [docs/product/](docs/product/) | Sample NDA for the pilot. The PDF stays in this folder |
| [docs/client-handoff.md](docs/client-handoff.md) | Client handoff checklist |
| [scripts/](scripts/) | Rebuilds the sample NDA PDF. The image does not copy this folder |
| [vendor/demo-kit/](vendor/demo-kit/) | Shared header, theme, icons, and fonts |
| [.env.example](.env.example) | Product knobs. Copy to `.env`. Never commit a filled file |
| [AGENTS.md](AGENTS.md) | This guide |
| [.cursor/rules/](.cursor/rules/) | How agents are allowed to work |
| [.github/workflows/ci.yml](.github/workflows/ci.yml) | Style check and automated tests |
| [.github/ISSUE_TEMPLATE/card.md](.github/ISSUE_TEMPLATE/card.md) | Card form for a new issue |
| [.github/pull_request_template.md](.github/pull_request_template.md) | Short form for a pull request |

## Code structure

Stages under `src/ai_doc` are deep modules.

- An entry file named after the stage reads like a table of contents.
- One file per step, with one public function.
- Helpers stay private, with a leading underscore.
- Do not import an underscore name across files.
- Do not add pass-through modules or tiny one-function modules.
- Each step reads only its own settings group, and only routing code passes the whole settings object.

Retrieve's public step functions are `find_candidates`, `rank`, `narrow_to_section`, and `build_context`. `find.py` also exports `normalize_scores`. `narrow.py` also exports the section helpers that rank and generate's sources use. Generate's public stage function is `generate`. Hosted providers fill the prompt from `prompt.py`. `providers/` keeps one file per hosted AI.

## Tests

From the repo root, on Python 3.12:

```bash
pip install -r requirements.txt
pip install pytest "ruff==0.17.6"
ruff check .
ruff format --check .
sh vendor/demo-kit/check-hash.sh
PYTHONPATH=src:apps/demo pytest tests/ -q
```

Fast local run, without the browser and without the embedding model:

```bash
PYTHONPATH=src:apps/demo pytest tests/ -q -m "not browser and not slow"
```

Browser tests only:

```bash
PYTHONPATH=src:apps/demo pytest tests/ -q -m browser
```

`vendor/demo-kit/VERSION` must read `3`. CI installs Playwright and Chromium before pytest so the browser tests can run. A browser test skips when Playwright is missing. The commands are also in [tests/README.md](tests/README.md).

## For the agents

Do:

- Read this guide and stay inside the current issue.
- Match the code that is already here. Formatting does not change what the app does.
- Keep secrets out of git. New product settings go in `.env.example` with an empty value.
- Write plain words, with no em dashes.

Don't:

- Merge. Roxana reviews and merges.
- Force-push, rebase a shared branch, or change who can see the repository.
- Weaken a test so it passes.
- Invent numbers, prices, or hosting details in public writing.
- Add a second Ruff config. The only one is in `pyproject.toml`.
