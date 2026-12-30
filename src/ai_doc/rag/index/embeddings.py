"""Text embeddings without LangChain dependencies.

The real MiniLM wrapper lives in minilm.py. The test stub lives in fake_embeddings.py.
"""

from ai_doc.rag.index.fake_embeddings import DeterministicFakeEmbeddings
from ai_doc.rag.index.minilm import SentenceTransformerEmbeddings

__all__ = [
    "DeterministicFakeEmbeddings",
    "SentenceTransformerEmbeddings",
]
