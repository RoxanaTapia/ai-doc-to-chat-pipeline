# Configs

`config.yaml` holds the document, search, Sources panel, and answer knobs. `prompts.yaml` holds the prompt the hosted model follows.

Change a value only when you mean to change how a new document is cut, searched, or answered. Re-index after a chunking or embedding change.

## config.yaml

| Section | Key | What it does | When to change it |
|---|---|---|---|
| `chunking` | `chunk_size` | Characters in one chunk | Chunks feel too long or too short for your documents |
| `chunking` | `chunk_overlap` | Shared characters between neighboring chunks | A clause is often split across two chunks |
| `chunking` | `split_on_legal_headers` | Split at numbered or title-style clause headers | Your files are not contracts with those headers |
| `embeddings` | `model_name` | Local model that turns chunks into vectors | You need a different embedding model |
| `rag` | `top_k` | Chunks kept for the answer | Answers miss a needed passage, or include too many |
| `rag` | `fetch_k` | Dense candidates fetched before rerank | Search needs a wider or narrower first pool |
| `rag` | `early_page_max` | Prefer dense hits from pages at or before this number | Useful text sits later in long files |
| `rag.ui` | `sources_display_max` | Sources listed under an answer | The Sources panel should show more or fewer quotes |
| `rag.ui` | `source_preview_chars` | Characters shown in each source preview | Previews are too short or too long |
| `rag.retrieval` | `strategy` | `semantic`, or `hybrid` with BM25 | Keyword lookup matters more or less than meaning |
| `rag.retrieval` | `bm25_fetch_k` | BM25 candidate pool | Hybrid search misses exact terms |
| `rag.retrieval` | `rrf_k` | Reciprocal rank fusion constant | You are tuning how dense and BM25 ranks mix |
| `rag.retrieval` | `dense_weight` | Dense rank weight in fusion | Meaning search should count more or less |
| `rag.retrieval` | `bm25_weight` | BM25 rank weight in fusion | Keyword search should count more or less |
| `rag.retrieval.reranker` | `enabled` | Cross-encoder after fusion | The live demo leaves this off so the first question stays fast |
| `rag.retrieval.reranker` | `model_name` | Cross-encoder model | You are changing the reranker |
| `rag.retrieval.reranker` | `top_n` | Candidates the reranker scores | Rerank should look at more or fewer hits |
| `rag.retrieval` | `max_chunks_per_page` | Cap chunks kept from one page | One page crowds out the rest of the answer |
| `rag.retrieval` | `dedupe_similar_chunks` | Drop near-duplicate source chunks | Repeated passages clutter Sources |
| `rag.retrieval` | `dedupe_prefix_chars` | Prefix length used to spot those duplicates | Dedupe is too strict or too loose |
| `rag.retrieval` | `context_sufficiency_guard` | Skip the model when context cannot answer | You want the model to try even on thin context |
| `rag.retrieval.section_aware` | `enabled` | Boost or filter when the question names a section | Questions never name a section |
| `rag.retrieval.section_aware` | `boost` | Score boost for chunks in that section | Section questions still miss the named clause |
| `rag.retrieval.section_aware` | `min_chunks` | Matches needed before the section boost applies | The boost fires too often or too rarely |
| `rag.retrieval.section_aware` | `hard_context_filter` | Answer and Sources use section-matching chunks only | A section question should still see nearby clauses |
| `rag.retrieval.section_aware` | `context_min_chunks` | Matches needed before the hard filter applies | The hard filter fires too often or too rarely |
| `rag.generation` | `provider` | Hosted default when `LLM_PROVIDER` is empty | You are changing the default hosted model family |
| `rag.generation` | `anthropic_model` | Claude model id | You are changing the Claude model |
| `rag.generation` | `openai_model` | OpenAI model id | You are changing the OpenAI model |
| `rag.generation` | `xai_model` | Grok model id | You are changing the Grok model |
| `rag.generation` | `max_new_tokens` | Longest answer the model may write | Answers are cut off, or run too long |
| `rag.generation` | `temperature` | Sampling heat, used only when `do_sample` is true | You turned sampling on and want more or less variety |
| `rag.generation` | `top_p` | Loaded with the other generation knobs | Leave this unless you are changing sampling |
| `rag.generation` | `do_sample` | `false` keeps the answer deterministic | You want sampled answers |
| `rag.generation` | `timeout_seconds` | Seconds to wait for the model | Calls time out too soon, or hang too long |

`LLM_PROVIDER` wins when it is set. Otherwise dummy mode chooses the placeholder, or `generation.provider` from this file. Each hosted provider needs its own key. Dummy mode needs no key.

## prompts.yaml

The prompt is written for contract and NDA questions. It expects clauses, parties, duties, and penalties.

## Adapting the prompt

Rewrite the `template` key under `rag_prompt` so it matches your documents.

Keep these parts:

- Answer only from the provided context.
- Do not quote the document, and do not write a page citation. The screen already shows the source quote.
- If the document does not cover the question, reply with exactly: "This isn't in the document, so I won't guess. Ask about something it covers."

Leave `{context}` and `{question}` in the template. The app fills those in.
