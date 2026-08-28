import logging
from typing import Any

import openai

from promptpipe.core.exceptions import (
    AuthenticationError,
    ContextLengthExceededError,
    ModelError,
    ProviderUnavailableError,
    RateLimitError,
)
from promptpipe.embeddings.base import BaseEmbeddings

logger = logging.getLogger(__name__)

_PROVIDER_ERRORS = (
    openai.RateLimitError,
    openai.APIStatusError,
    openai.APIConnectionError,
    openai.OpenAIError,
)

_CONTEXT_LENGTH_MARKERS = ("context length", "maximum context", "too many tokens")
_MAX_BATCH_SIZE = 2048


def _map_error(e: Exception) -> ModelError:
    """Translate an SDK exception into the framework's error taxonomy."""
    if isinstance(e, openai.RateLimitError):
        return RateLimitError(f"OpenAI API rate limited: {e}")
    if isinstance(e, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return AuthenticationError(f"OpenAI authentication failed: {e}")
    message = str(e).lower()
    if isinstance(e, openai.BadRequestError) and any(
        marker in message for marker in _CONTEXT_LENGTH_MARKERS
    ):
        return ContextLengthExceededError(f"OpenAI input too long: {e}")
    if isinstance(e, (openai.APIConnectionError, openai.InternalServerError)):
        return ProviderUnavailableError(f"OpenAI API unavailable: {e}")
    return ModelError(f"OpenAI API request failed: {e}")


class OpenAIEmbeddings(BaseEmbeddings):
    """Real vector embedding provider using the OpenAI SDK.

    This class supports batch chunking up to 2048 inputs per request and provides
    both synchronous and native asynchronous embedding execution.
    """

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        client: openai.OpenAI | None = None,
        async_client: openai.AsyncOpenAI | None = None,
    ):
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.client = (
            client if client is not None else self._build_client(openai.OpenAI)
        )
        self._async_client = async_client

    def _build_client(self, cls: type[Any]) -> Any:
        options: dict[str, Any] = {}
        if self.api_key is not None:
            options["api_key"] = self.api_key
        if self.base_url is not None:
            options["base_url"] = self.base_url
        if self.timeout is not None:
            options["timeout"] = self.timeout
        if self.max_retries is not None:
            options["max_retries"] = self.max_retries
        return cls(**options)

    @property
    def async_client(self) -> openai.AsyncOpenAI:
        """The async SDK client, created lazily since most paths never await."""
        if self._async_client is None:
            self._async_client = self._build_client(openai.AsyncOpenAI)
        return self._async_client

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), _MAX_BATCH_SIZE):
            chunk = texts[i : i + _MAX_BATCH_SIZE]
            try:
                response = self.client.embeddings.create(
                    input=chunk, model=self.model_name
                )
                sorted_data = sorted(response.data, key=lambda x: x.index)
                all_embeddings.extend(item.embedding for item in sorted_data)
            except _PROVIDER_ERRORS as e:
                raise _map_error(e) from e

        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), _MAX_BATCH_SIZE):
            chunk = texts[i : i + _MAX_BATCH_SIZE]
            try:
                response = await self.async_client.embeddings.create(
                    input=chunk, model=self.model_name
                )
                sorted_data = sorted(response.data, key=lambda x: x.index)
                all_embeddings.extend(item.embedding for item in sorted_data)
            except _PROVIDER_ERRORS as e:
                raise _map_error(e) from e

        return all_embeddings

    async def aembed_query(self, text: str) -> list[float]:
        results = await self.aembed_documents([text])
        return results[0]

    async def ainvoke(self, input_data: list[str], **kwargs: Any) -> list[list[float]]:
        return await self.aembed_documents(input_data)
