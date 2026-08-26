from abc import ABC, abstractmethod

from promptpipe.core.documents import Document


class BaseVectorStore(ABC):
    """Abstract interface for vector-backed document storage.

    A vector store embeds texts into an index at write time and answers
    ranked similarity queries against that index at read time. Retrievers,
    not pipelines, decide how results are consumed — anything implementing
    this contract composes with :class:`VectorStoreRetriever` unchanged.
    """

    @abstractmethod
    def add_texts(
        self,
        texts: list[str],
        metadatas: list[dict] | None = None,
    ) -> list[str]:
        """Embed and index raw texts, returning the ids they were stored under."""
        ...

    def add_documents(self, documents: list[Document]) -> list[str]:
        """Embed and index Documents, preserving their metadata."""
        return self.add_texts(
            [doc.page_content for doc in documents],
            [dict(doc.metadata) for doc in documents],
        )

    @abstractmethod
    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: dict | None = None,
    ) -> list[tuple[Document, float]]:
        """Return the k most similar documents with their similarity scores."""
        ...

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: dict | None = None,
    ) -> list[Document]:
        """Return the k most similar documents to the query."""
        return [
            doc
            for doc, _ in self.similarity_search_with_score(query, k=k, filter=filter)
        ]
