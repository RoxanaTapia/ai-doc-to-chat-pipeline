"""Ask, retrieve: resume a saved search, or one timed search for the chunks."""

from __future__ import annotations

import functools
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
    """The search a rerun already finished, or a fresh search that is then saved.

    Story: a stopped ask already found its chunks; reuse them.
    Steps: reuse the saved search, or run a fresh search and save it.
    Downstream: retrieve_chunks publishes the result.
    """
    # Step 1: a rerun reuses the search it already finished.
    saved = load_saved_search(attempt)
    if saved is not None:
        return saved
    # Step 2: run a fresh search and save it for reruns.
    retrieved = search_chunks(attempt.question, settings=settings, clock=clock)
    save_search(attempt, retrieved)
    return retrieved


def search_chunks(
    question: str,
    *,
    settings: DemoSettings,
    clock: LookUpClock,
) -> Retrieved:
    """Run ``engine.retrieve`` once under the ask time budget.

    Story: one question becomes ranked chunks and a context string.
    Steps: read the search inputs, prepare one retrieve call, then run it
    within the ask time limit.
    Downstream: retrieve_chunks saves and publishes the result.
    """
    # Step 1: read the search inputs (indexes, strategy, reranker on or off).
    search = read_search_inputs(settings)
    # Step 2: prepare one engine.retrieve call with its options and reranker.
    retrieve_once = functools.partial(
        engine.retrieve,
        question,
        indexes=search.indexes,
        config=settings.search.retrieval_config,
        reranker=_reranker(search, settings),
        options=_retrieve_options(search, settings),
    )
    # Step 3: run it once within the ask time limit.
    return _within_time_limit(retrieve_once, clock)


def _within_time_limit(call: Callable[[], Retrieved], clock: LookUpClock) -> Retrieved:
    """Run one retrieve call inside the ask time budget, or raise RetrievalFailed."""
    try:
        return run_with_timeout(call, clock.seconds_left())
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
