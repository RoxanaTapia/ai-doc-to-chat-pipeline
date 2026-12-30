"""Document: sample or upload, then make the PDF searchable.

Flow, in order:
1. prepare: the short entry the tour calls
2. load_sample: the walkthrough NDA on first paint
3. take_upload: the picker, the cache, and the document resets
4. upload_limits: who may upload, and how large a PDF may be
5. make_searchable: extract, chunk, and index
6. status: the one line that says when the visitor can ask
7. find_quote: match a cited passage on a loaded page

Callers import the stage modules directly. This package does not re-export them.
"""
