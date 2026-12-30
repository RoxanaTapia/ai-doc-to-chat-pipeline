"""Ask: what happens when a visitor asks a question.

Flow, in order:
1. question: queue one Send, start or resume the attempt, finish when the reply is stored
2. look_up: retrieve the chunks, then generate the answer
3. retrieve: search the document, or reuse the search a rerun already finished
4. generate: context guard, usage cap, then one model call
5. timeout, stage_log, and answer_once: keep that one look-up alive across Streamlit reruns

Callers import the stage modules directly. This package does not re-export them.
"""
