"""Ask: what happens when a visitor asks a question.

Flow, in order:
1. answer_once: queue one Send, start or resume the attempt, one model call, finish
2. answer_question: retrieve the chunks, then generate the answer
3. retrieve: search the document, or reuse the search a rerun already finished
4. generate: context guard, usage cap, then one model call
5. timeout and stage_log: the look-up budget and one log line per stage

Callers import the stage modules directly. This package does not re-export them.
"""
