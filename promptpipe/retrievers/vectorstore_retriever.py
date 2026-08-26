from typing import Any

from promptpipe.core.documents import Document
from promptpipe.core.runnable import Runnable
from promptpipe.vectorstores.base import BaseVectorStore


class VectorStoreRetriever(Runnable[str, list[Document]]):
    """Wraps a vector store as a Runnable that maps a query to relevant Documents.

    Being a plain Runnable means retrieval composes with everything else:
    `retriever | <adapter> | prompt | llm | parser` is all it takes to build
    the skeleton of a RAG pipeline. Accepts any BaseVectorStore — the bundled
    in-memory and FAISS stores, or your own implementation of the contract.
    """

    def __init__(
        self,
        vectorstore: BaseVectorStore,
        k: int = 4,
        filter: dict | None = None,
    ):
        """Initialize the retriever.

        Args:
            vectorstore: The store to search (any BaseVectorStore).
            k: Number of documents to return per query.
            filter: Optional metadata filter applied to every query (e.g.
                {"topic": "geo"}), so one retriever can be scoped to a subset.
        """
        self.vectorstore = vectorstore
        self.k = k
        self.filter = filter

    def invoke(self, input_data: str, **kwargs: Any) -> list[Document]:
        """Retrieve the k most similar documents for the input query."""
        return self.vectorstore.similarity_search(
            input_data, k=self.k, filter=self.filter
        )
