"""Ask, retrieve: resume a saved search, or one timed search for the chunks."""

from __future__ import annotations

from collections.abc import Callable

from ai_doc import retrieve as engine
from ask.models import AskStart, LookUpClock, RetrievalFailed, Retrieved, SearchInputs
from ask.stage_log import log_ask_stage
from ask.timeout import AskTimeoutError, run_with_timeout
from setup.settings import DemoSettings

from .resources import cross_encoder, read_search_inputs
from .session import load_saved_search, publish_retrieval, save_search


def retrieve_chunks(
    attempt: AskStart,
    *,
    settings: DemoSettings,
    clock: LookUpClock,
) -> Retrieved:
    """Reuse a saved search, or run one timed search, then publish the chunks.

    Story: a rerun reuses the search it already finished; otherwise one search runs.
    Steps: log a fresh start, reuse or run the search, then publish the chunks.
    Downstream: generate writes the answer from the published chunks.
    """
    # Step 1: log the start of a fresh ask (a resumed attempt already logged it).
    if not attempt.resuming:
        log_ask_stage("start", attempt=attempt.log_id)
    # Step 2: reuse the search a rerun already finished, or run and save a new one.
    retrieved = _saved_or_new_search(attempt, settings=settings, clock=clock)
    # Step 3: publish the chunks for the page.
    return publish_retrieval(attempt.question, retrieved)


def _saved_or_new_search(
    attempt: AskStart,
    *,
    settings: DemoSettings,
    clock: LookUpClock,
) -> Retrieved:
    """The search a rerun already finished, or a fresh search that is then saved."""
    saved = load_saved_search(attempt)
    if saved is not None:
        return saved
    search = read_search_inputs(settings)
    retrieved = search_chunks(
        attempt.question,
        search=search,
        settings=settings,
        clock=clock,
    )
    save_search(attempt, retrieved)
    return retrieved


def search_chunks(
    question: str,
    *,
    search: SearchInputs,
    settings: DemoSettings,
    clock: LookUpClock,
) -> Retrieved:
    """Run ``engine.retrieve`` once under the ask time budget.

    Story: one question becomes ranked chunks and a context string.
    Steps: build the retrieve options, then retrieve under the timeout.
    Downstream: retrieve_chunks saves and publishes the result.
    """
    # Step 1: build the retrieve options.
    options = _retrieve_options(search, settings)
    reranker = _reranker(search, settings)

    def run() -> Retrieved:
        return engine.retrieve(
            question,
            indexes=search.indexes,
            config=settings.search.retrieval_config,
            reranker=reranker,
            options=options,
        )

    try:
        # Step 2: run engine.retrieve once under the ask time budget.
        return run_with_timeout(run, clock.seconds_left())
    except AskTimeoutError as error:
        raise RetrievalFailed(error, partial=Retrieved()) from error


def _retrieve_options(search: SearchInputs, settings: DemoSettings) -> engine.RetrieveOptions:
    """The retrieve options for this search."""
    return engine.RetrieveOptions(
        strategy=search.strategy,
        limit=search.candidate_limit,
        hard_section_filter=settings.search.hard_context_filter,
        section_min_chunks=settings.search.context_min_chunks,
        use_page_separators=search.use_page_separators,
    )


def _reranker(
    search: SearchInputs,
    settings: DemoSettings,
) -> Callable[..., object] | None:
    """The cross-encoder predict call, or None when rerank is off."""
    if not search.enable_reranker:
        return None

    def predict(pairs: list[tuple[str, str]]) -> object:
        return cross_encoder(settings.search.reranker_model_name).predict(pairs)

    return predict
