import json
import threading
import uuid
from pathlib import Path

import numpy as np

from promptpipe.core.documents import Document
from promptpipe.embeddings.base import BaseEmbeddings
from promptpipe.vectorstores.base import BaseVectorStore


class InMemoryVectorStore(BaseVectorStore):
    """A minimal vector store that keeps documents and their embeddings in RAM.

    Retrieval is plain cosine similarity over numpy arrays — no external
    database. The embedding model is injected explicitly rather than imported,
    so the same store works against a real provider or a fake in tests.

    Thread-safe: writes serialize against reads via an internal lock, so
    ingestion can run while queries are in flight. State is process-local;
    :meth:`save` / :meth:`load` persist it across restarts.
    """

    def __init__(self, embeddings: BaseEmbeddings):
        """Initialize the store.

        Args:
            embeddings: The embedding model used both to index added texts and
                to embed queries at search time.
        """
        self.embeddings = embeddings
        self._lock = threading.RLock()
        self._ids: list[str] = []
        self._documents: list[Document] = []
        self._vectors: list[list[float]] = []

    def add_texts(
        self,
        texts: list[str],
        metadatas: list[dict] | None = None,
    ) -> list[str]:
        """Embed and index raw texts, returning the ids they were stored under."""
        if metadatas is not None and len(metadatas) != len(texts):
            raise ValueError("metadatas must be the same length as texts")

        metadatas = metadatas or [{} for _ in texts]
        vectors = self.embeddings.embed_documents(texts)
        ids = [uuid.uuid4().hex for _ in texts]
        with self._lock:
            for id, text, metadata, vector in zip(ids, texts, metadatas, vectors):
                self._store(id, text, metadata, self._normalize(vector))
        return ids

    def _store(self, id: str, text: str, metadata: dict, vector: list[float]) -> None:
        """Persist one embedded item; subclasses extend this to index the vector."""
        self._ids.append(id)
        self._documents.append(Document(page_content=text, metadata=metadata))
        self._vectors.append(vector)

    def add_documents(self, documents: list[Document]) -> list[str]:
        """Embed and index Documents, preserving their metadata."""
        return super().add_documents(documents)

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: dict | None = None,
    ) -> list[tuple[Document, float]]:
        """Return the k most similar documents with their cosine similarity."""
        # Snapshot candidates under the lock, score outside it — the lists are
        # append-only, so captured references stay valid after release.
        query_vector = np.asarray(self._normalize(self.embeddings.embed_query(query)))
        with self._lock:
            candidates = [
                i
                for i, doc in enumerate(self._documents)
                if filter is None
                or all(doc.metadata.get(key) == value for key, value in filter.items())
            ]
            if not candidates:
                return []
            documents = [self._documents[i] for i in candidates]
            matrix = np.asarray([self._vectors[i] for i in candidates])

        scores = matrix @ query_vector
        order = np.argsort(scores)[::-1][:k]
        return [(documents[i], float(scores[i])) for i in order]

    def save(self, path: str | Path) -> None:
        """Serialize the store's contents to a JSON file.

        Vectors, documents (with metadata), and ids are all that is needed to
        reconstruct searches — re-embedding on startup costs nothing this way.
        """
        with self._lock:
            payload = {
                "ids": self._ids,
                "documents": [doc.model_dump() for doc in self._documents],
                "vectors": self._vectors,
            }
        Path(path).write_text(json.dumps(payload))

    @classmethod
    def load(
        cls, path: str | Path, embeddings: BaseEmbeddings
    ) -> "InMemoryVectorStore":
        """Rebuild a store previously written by :meth:`save`."""
        payload = json.loads(Path(path).read_text())
        store = cls(embeddings)
        with store._lock:
            store._ids = list(payload["ids"])
            store._documents = [
                Document.model_validate(d) for d in payload["documents"]
            ]
            store._vectors = [list(v) for v in payload["vectors"]]
        store._on_restore()
        return store

    def _on_restore(self) -> None:
        """Hook for subclasses to rebuild derived state (e.g. a FAISS index)."""

    @staticmethod
    def _normalize(vector: list[float]) -> list[float]:
        """L2-normalize so a dot product is exactly cosine similarity."""
        array = np.asarray(vector, dtype=float)
        norm = float(np.linalg.norm(array))
        return (array / norm).tolist() if norm > 0 else array.tolist()
