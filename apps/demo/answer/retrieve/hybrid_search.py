"""Phase D, retrieve: stage 1 hybrid RRF search under the ask time budget."""

from __future__ import annotations

from ai_doc.rag.retrieve import FirstStageResult, first_stage_retrieval
from setup.settings import DemoSettings
from shared.models import LookUpClock, RetrievalKnobs
from shared.runtime import run_with_timeout


def hybrid_rrf_search(
    question: str,
    *,
    knobs: RetrievalKnobs,
    settings: DemoSettings,
    clock: LookUpClock,
) -> FirstStageResult:
    """Stage 1: FAISS finds chunks close in meaning, BM25 finds chunks sharing
    the question's words, and RRF merges the two rankings, all under the time
    budget. With the developer's semantic switch on, only FAISS runs.

    Story: meaning search and word search feed one ranking before rerank.
    Steps: run ``first_stage_retrieval`` inside ``search``, under the ask time budget.
    Downstream: stage 2 ``rerank`` reshapes these candidates when it is on.
    """

    def search() -> FirstStageResult:
        return first_stage_retrieval(
            question,
            strategy=knobs.strategy,
            indexes=knobs.indexes,
            config=settings.retrieval_config,
            limit=knobs.candidate_limit,
        )

    return run_with_timeout(search, clock.seconds_left())
