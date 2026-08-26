from abc import ABC, abstractmethod

from promptpipe.core.documents import Document


class BaseTextSplitter(ABC):
    """Abstract interface for splitting Documents into smaller chunks.

    Splitters sit between loaders and vector stores: embedding models have
    limited context windows and retrieval works better over small, focused
    chunks than whole documents. Implementations must keep every produced
    chunk within `chunk_size` characters.
    """

    @abstractmethod
    def split_text(self, text: str) -> list[str]:
        """Split a single string into a list of chunk strings."""
        ...

    def split_documents(self, documents: list[Document]) -> list[Document]:
        """Split Documents into smaller Documents, preserving their metadata."""
        split_docs: list[Document] = []
        for doc in documents:
            for chunk in self.split_text(doc.page_content):
                split_docs.append(
                    Document(page_content=chunk, metadata=dict(doc.metadata))
                )
        return split_docs
