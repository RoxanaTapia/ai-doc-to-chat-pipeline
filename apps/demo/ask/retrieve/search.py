"""Ask, retrieve: knobs, resume, one timed search for the chunks that answer."""

from __future__ import annotations

from collections.abc import Callable

from ai_doc import retrieve as engine
from ask.models import AskStart, LookUpClock, RetrievalFailed, RetrievalKnobs, Retrieved
from ask.stage_log import log_ask_stage
from ask.timeout import AskTimeoutError, run_with_timeout
from setup.settings import DemoSettings

from .resources import cross_encoder, read_retrieval_knobs
from .session import load_saved_search, publish_retrieval, save_search


def retrieve_chunks(
    attempt: AskStart,
    *,
    settings: DemoSettings,
    clock: LookUpClock,
) -> Retrieved:
    """Knobs, resume a saved search, or one timed ``engine.retrieve`` call.

    Story: a rerun reuses the search it already finished; otherwise one search runs.
    Steps: knobs, resume or start, then one timed retrieve.
    Downstream: generate writes the answer from the published chunks.
    """
    # Step 1: the knobs for this search (strategy, store, BM25, reranker).
    knobs = read_retrieval_knobs(settings)
    # Step 2: a rerun reuses the search it already finished.
    saved = load_saved_search(attempt)
    if not attempt.resuming:
        log_ask_stage("start", attempt=attempt.log_id)
    if saved is not None:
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
    """Run ``engine.retrieve`` once under the ask time budget.

    Story: one question becomes ranked chunks and a context string.
    Steps: build the reranker when it is on, then retrieve under the timeout.
    Downstream: retrieve_chunks publishes and stashes the result.
    """

    def run() -> engine.Retrieval:
        return engine.retrieve(
            question,
            indexes=knobs.indexes,
            config=settings.search.retrieval_config,
            reranker=_reranker(knobs, settings),
            options=engine.RetrieveOptions(
                strategy=knobs.strategy,
                limit=knobs.candidate_limit,
                hard_section_filter=settings.search.hard_context_filter,
                section_min_chunks=settings.search.context_min_chunks,
                use_page_separators=knobs.use_page_separators,
            ),
        )

    try:
        # Step 1: one retrieve, cut off when the ask budget is spent.
        return run_with_timeout(run, clock.seconds_left())
    except AskTimeoutError as error:
        raise RetrievalFailed(error, partial=Retrieved()) from error


def _reranker(
    knobs: RetrievalKnobs,
    settings: DemoSettings,
) -> Callable[..., object] | None:
    """The cross-encoder predict call, or None when rerank is off."""
    if not knobs.enable_reranker:
        return None

    def predict(pairs: list[tuple[str, str]]) -> object:
        return cross_encoder(settings.search.reranker_model_name).predict(pairs)

    return predict
