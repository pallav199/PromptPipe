import asyncio
from abc import abstractmethod
from typing import Any

from promptpipe.core.runnable import Runnable


class BaseEmbeddings(Runnable[list[str], list[list[float]]]):
    """Abstract interface for turning text into dense vectors.

    Embeddings power semantic retrieval: texts that mean similar things land
    near each other in vector space, which is what makes similarity search
    over a vector store possible. Concrete implementations wrap real providers
    (OpenAI, Anthropic-backed models, local sentence-transformers); tests use
    a fake so no network calls are ever required.
    """

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents for indexing into a vector store."""
        ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single query for similarity search against indexed documents."""
        ...

    def invoke(self, input_data: list[str], **kwargs: Any) -> list[list[float]]:
        """Implement the Runnable interface by delegating to `.embed_documents()`."""
        return self.embed_documents(input_data)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents asynchronously.

        Default implementation offloads the synchronous .embed_documents() to a
        worker thread via asyncio.to_thread. Providers with native async SDKs
        should override this method.
        """
        return await asyncio.to_thread(self.embed_documents, texts)

    async def aembed_query(self, text: str) -> list[float]:
        """Embed a single query asynchronously.

        Default implementation offloads the synchronous .embed_query() to a
        worker thread via asyncio.to_thread. Providers with native async SDKs
        should override this method.
        """
        return await asyncio.to_thread(self.embed_query, text)

    async def ainvoke(self, input_data: list[str], **kwargs: Any) -> list[list[float]]:
        """Implement the Runnable async interface by delegating to `.aembed_documents()`."""
        return await self.aembed_documents(input_data)
