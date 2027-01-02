# Demo

The Streamlit pilot. `app.py` is the short table of contents. From the repo root, start it with `python deploy/start/warm_start.py`.

Visit order:

- `setup/`: settings, env, session, and start
- `pdf/`: sample or upload, then `render_document()` makes the PDF searchable
- `question/`: `handle_question()`, then `retrieve()` and `generate()`
- `tour/`: the five screens in `tour/flow.py`

The five screens: story, ask, not in the document, your turn, done.

Styles: `tour/style/inject.py` joins the area CSS and JS, then writes them into `static/generated/`.
