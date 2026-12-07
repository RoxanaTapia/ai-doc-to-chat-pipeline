# Configs

## 📄 The two files

`config.yaml` names the embedding model and the retrieval settings: chunk size, how many chunks to fetch, and whether section matching is on.

`prompts.yaml` is the prompt the hosted AI follows when it writes the answer.

## 📜 Written for contracts

The prompt is written for contract and NDA questions. It expects clauses, parties, duties, and penalties.

## ✏️ Adapting it

Rewrite the `template` key under `rag_prompt` so it matches your documents.

Keep these parts:

- Answer only from the provided context.
- Cite the page and the header text the excerpt actually shows.
- If the document does not cover the question, reply with exactly: "This isn't in the document, so I won't guess. Ask about something it covers."

Leave `{context}` and `{question}` in the template. The app fills those in.
