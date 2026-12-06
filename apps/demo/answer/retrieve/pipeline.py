"""Phase D, retrieve: knobs, resume, one engine retrieve under the ask timeout."""

from __future__ import annotations

from ai_doc.rag import retrieve as engine
from setup.settings import DemoSettings
from shared.models import AskStart, LookUpClock, RetrievalFailed, RetrievalKnobs, Retrieved
from shared.runtime import AskTimeoutError, log_ask_stage, run_with_timeout

from .resources import cross_encoder, read_retrieval_knobs
from .session import load_saved_search, publish_retrieval, save_search


def retrieve_chunks(
    attempt: AskStart,
    *,
    settings: DemoSettings,
    clock: LookUpClock,
) -> Retrieved:
    """Retrieve: find the chunks that answer the question.

    Story: read the knobs, reuse a finished search on resume, or search fresh.
    Steps: knobs, resume check, one engine retrieve under the ask time budget.
    Downstream: ``generate_answer`` writes from the returned context.
    """
    # Step 1: the knobs for this search (strategy, store, BM25, reranker).
    knobs = read_retrieval_knobs(settings)
    # Step 2: a rerun reuses the search it already finished.
    saved = load_saved_search(attempt)
    if not attempt.resuming:
        log_ask_stage("start", question=attempt.question)
    if saved is not None:
        # This pass is finishing a look-up that already retrieved.
        # Do not retrieve again, and do not log retrieval_done again.
        return publish_retrieval(attempt.question, saved)
    # Step 3: one engine retrieve for the whole recipe, under the ask timeout.
    retrieved = search_chunks(attempt.question, knobs=knobs, settings=settings, clock=clock)
    published = publish_retrieval(attempt.question, retrieved)
    save_search(attempt, retrieved)
    return published


def search_chunks(
    question: str,
    *,
    knobs: RetrievalKnobs,
    settings: DemoSettings,
    clock: LookUpClock,
) -> Retrieved:
    """Run ``engine.retrieve`` once under the ask time budget."""

    def run() -> engine.Retrieval:
        reranker = None
        if knobs.enable_reranker:

            def predict(pairs):
                return cross_encoder(settings.reranker_model_name).predict(pairs)

            reranker = predict
        return engine.retrieve(
            question,
            indexes=knobs.indexes,
            config=settings.retrieval_config,
            strategy=knobs.strategy,
            limit=knobs.candidate_limit,
            reranker=reranker,
            hard_section_filter=settings.section_hard_context_filter,
            section_min_chunks=settings.section_context_min_chunks,
            use_page_separators=knobs.use_page_separators,
        )

    try:
        return run_with_timeout(run, clock.seconds_left())
    except AskTimeoutError as error:
        raise RetrievalFailed(error, partial=Retrieved()) from error
