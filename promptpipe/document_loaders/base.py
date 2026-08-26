from abc import ABC, abstractmethod

from promptpipe.core.documents import Document


class BaseDocumentLoader(ABC):
    """Abstract interface for turning raw sources into Documents.

    Loaders are the entry point of the ingestion pipeline: they read a source
    (file, URL, database) and normalize it into `Document` objects that the
    rest of the framework (splitters, embedders, vector stores) understands.
    """

    @abstractmethod
    def load(self) -> list[Document]:
        """Load the source and return it as a list of Documents."""
        ...
