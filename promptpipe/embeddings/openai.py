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
)

_CONTEXT_LENGTH_MARKERS = ("context length", "maximum context", "too many tokens")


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
    
    This class supports batching natively and provides robust error handling.
    """

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        api_key: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        client: openai.OpenAI | None = None,
    ):
        self.model_name = model_name
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.client = client if client is not None else self._build_client(openai.OpenAI)

    def _build_client(self, cls):
        options: dict[str, Any] = {}
        if self.api_key is not None:
            options["api_key"] = self.api_key
        if self.timeout is not None:
            options["timeout"] = self.timeout
        if self.max_retries is not None:
            options["max_retries"] = self.max_retries
        return cls(**options)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
            
        try:
            # Note: The OpenAI API supports batches up to 2048 inputs.
            # In a robust implementation, this would handle batching internally,
            # but for this basic implementation we pass it straight through.
            response = self.client.embeddings.create(
                input=texts,
                model=self.model_name
            )
            # Ensure the order matches the input list
            response.data.sort(key=lambda x: x.index)
            return [item.embedding for item in response.data]
        except _PROVIDER_ERRORS as e:
            raise _map_error(e) from e

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
