"""PDF: sample or upload, then make the PDF searchable.

Flow, in order:
1. open_pdf: load the sample when the page opens
2. pdf_panel: paint the header, uploader, and status, then make the PDF searchable
3. load_sample: the walkthrough NDA on first paint
4. take_upload: the picker, the cache, and the document resets
5. upload_limits: who may upload, and how large a PDF may be
6. make_searchable: extract, chunk, and index
7. status: the one line that says when the visitor can ask
8. find_quote: match a cited passage on a loaded page

Callers import the stage modules directly. This package does not re-export them.
"""
