"""FAISS-backed vector store: same contract as InMemoryVectorStore, faster kernel."""

from typing import Any

import numpy as np

from promptpipe.embeddings.base import BaseEmbeddings
from promptpipe.vectorstores.in_memory import InMemoryVectorStore

try:
    import faiss

    _FAISS_UNAVAILABLE: str | None = None
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    faiss = None  # type: ignore[assignment]
    _FAISS_UNAVAILABLE = (
        f"faiss is not installed ({exc}). Install it with "
        "`pip install faiss-cpu` to use FaissVectorStore."
    )


class FaissVectorStore(InMemoryVectorStore):
    """Vector store using a FAISS IndexFlatIP for the similarity search.

    Storage (documents, metadata, ids) stays in Python exactly like the
    in-memory store; only the scoring kernel moves to FAISS, which matters
    once collections grow past what a numpy matmul per query handles well.
    Vectors are L2-normalized before indexing, so inner product == cosine.

    Index mutation and search share the store lock, so ingesting while
    querying is safe.
    """

    def __init__(self, embeddings: BaseEmbeddings):
        """Initialize the store.

        Raises:
            ImportError: If the optional `faiss-cpu` package is not installed.
        """
        super().__init__(embeddings)
        if faiss is None:
            raise ImportError(_FAISS_UNAVAILABLE)
        # Built lazily on first add — the index dimension comes from the first
        # embedded vector, since BaseEmbeddings doesn't declare its width.
        self._index: Any = None

    def _store(self, id: str, text: str, metadata: dict, vector: list[float]) -> None:
        """Persist the item and add its vector to the FAISS index.

        Called with the store lock held (RLock, via add_texts), which is what
        keeps concurrent index.add() calls serialized.
        """
        super()._store(id, text, metadata, vector)
        if self._index is None:
            self._index = faiss.IndexFlatIP(len(vector))
        self._index.add(np.asarray([vector], dtype="float32"))

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: dict | None = None,
    ) -> list[tuple[Any, float]]:
        """Return the k most similar documents via FAISS-ranked cosine search."""
        if not self._documents or self._index is None:
            return []

        query_vector = np.asarray(
            [self._normalize(self.embeddings.embed_query(query))], dtype="float32"
        )
        # A flat index brute-forces anyway, so asking for the full ranking and
        # filtering afterwards gives exact results with simple code. The search
        # itself holds the lock so it cannot interleave with index.add().
        with self._lock:
            scores, positions = self._index.search(query_vector, len(self._ids))

        matches: list[tuple[Any, float]] = []
        for position, score in zip(positions[0], scores[0]):
            if position == -1:
                continue
            doc = self._documents[position]
            if filter is None or all(
                doc.metadata.get(key) == value for key, value in filter.items()
            ):
                matches.append((doc, float(score)))
            if len(matches) == k:
                break
        return matches

    def _on_restore(self) -> None:
        """Rebuild the FAISS index after :meth:`InMemoryVectorStore.load`."""
        if not self._vectors:
            return
        matrix = np.asarray(self._vectors, dtype="float32")
        self._index = faiss.IndexFlatIP(matrix.shape[1])
        self._index.add(matrix)
