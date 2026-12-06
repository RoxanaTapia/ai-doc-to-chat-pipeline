"""Type stubs for faiss-cpu (minimal coverage for what we use).

Story: faiss-cpu ships no type stubs, so we provide minimal local stubs
for the IndexFlatL2 methods and attributes our vector_store uses.
Steps: IndexFlatL2 constructor, add, search, ntotal, d.
Downstream: basedpyright picks these up from the typings/ stubPath.
"""

from typing import Tuple

import numpy as np
from numpy.typing import NDArray

class IndexFlatL2:
    """FAISS flat L2 index with exhaustive search."""

    def __init__(self, d: int) -> None:
        """Create a flat L2 index for vectors of dimension d."""
        ...

    def add(self, x: NDArray[np.float32]) -> None:
        """Add vectors to the index. x shape: (n, d)."""
        ...

    def search(
        self, x: NDArray[np.float32], k: int
    ) -> Tuple[NDArray[np.float32], NDArray[np.int64]]:
        """Search for k nearest neighbors. Returns (distances, indices)."""
        ...

    @property
    def ntotal(self) -> int:
        """Total number of vectors in the index."""
        ...

    @property
    def d(self) -> int:
        """Dimension of the indexed vectors."""
        ...
