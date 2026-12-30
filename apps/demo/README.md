# Demo

The Streamlit pilot. `app.py` is the short table of contents.

Visit order:

- `setup/`: settings, env, session, and start
- `document/`: sample or upload, then make the PDF searchable
- `ask/`: look up the question and write the answer with hosted AI
- `tour/`: the five screens in `tour/flow.py`

The five screens: story, ask, not in the document, your turn, done.

Styles: `tour/style/inject.py` joins the area CSS and JS, then writes them into `static/generated/`.
