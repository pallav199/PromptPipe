"""Anthropic Claude provider wrapper built directly on the official SDK."""

import logging
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import anthropic

from promptpipe.core.exceptions import (
    AuthenticationError,
    ContextLengthExceededError,
    ModelError,
    ProviderUnavailableError,
    RateLimitError,
)
from promptpipe.core.language_model import BaseLanguageModel, LLMResult

logger = logging.getLogger(__name__)

# Transient provider failures worth surfacing as ModelError. The SDK already
# retries connection errors / 408 / 409 / 429 / 5xx internally (configurable
# via max_retries), so what escapes here is final failure — no extra retry
# layer on top.
_PROVIDER_ERRORS = (
    anthropic.RateLimitError,
    anthropic.APIStatusError,
    anthropic.APIConnectionError,
)

_CONTEXT_LENGTH_MARKERS = ("prompt is too long", "context length")


def _extract_text(content_blocks: Any) -> str:
    """Concatenate all text blocks, skipping thinking/tool blocks.

    Never assume block 0 is text — models with thinking enabled can return a
    thinking block before the answer.
    """
    return "".join(
        block.text for block in content_blocks if getattr(block, "type", None) == "text"
    )


def _usage(raw_usage: Any) -> dict[str, int]:
    """Normalize Anthropic usage into the framework's token-stat vocabulary.

    Defensive against providers omitting fields (some models and streaming
    paths do): missing counters degrade to zero instead of raising.
    """
    prompt = getattr(raw_usage, "input_tokens", None) or 0
    completion = getattr(raw_usage, "output_tokens", None) or 0
    return {
        "prompt_tokens": int(prompt),
        "completion_tokens": int(completion),
        "total_tokens": int(prompt) + int(completion),
    }


def _map_error(e: Exception) -> ModelError:
    """Translate an SDK exception into the framework's error taxonomy.

    The mapping encodes retry policy: RateLimit/ProviderUnavailable are safe
    to retry with backoff; Authentication and ContextLength never are.
    """
    if isinstance(e, anthropic.RateLimitError):
        return RateLimitError(f"Anthropic API rate limited: {e}")
    if isinstance(e, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
        return AuthenticationError(f"Anthropic authentication failed: {e}")
    message = str(e).lower()
    if isinstance(e, anthropic.BadRequestError) and any(
        marker in message for marker in _CONTEXT_LENGTH_MARKERS
    ):
        return ContextLengthExceededError(f"Anthropic prompt too long: {e}")
    if isinstance(e, (anthropic.APIConnectionError, anthropic.InternalServerError)):
        return ProviderUnavailableError(f"Anthropic API unavailable: {e}")
    return ModelError(f"Anthropic API request failed: {e}")


class AnthropicChatModel(BaseLanguageModel):
    """Wrapper around the Anthropic Messages API.

    Supports sync generation, token streaming (sync and async), and native
    async calls against any current Claude model. Clients are injectable so
    unit tests run fully offline; in production they resolve credentials from
    ANTHROPIC_API_KEY (or an `ant auth login` profile) automatically via the
    SDK.

    After any completed call — generate, agenerate, stream, astream — the
    normalized token usage of that call is available as ``self.last_usage``,
    which is what lets :class:`UsageTracker` account for streamed responses.
    """

    def __init__(
        self,
        model_name: str = "claude-opus-5",
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int = 16000,
        timeout: float | None = None,
        max_retries: int | None = None,
        client: anthropic.Anthropic | None = None,
        async_client: anthropic.AsyncAnthropic | None = None,
    ):
        """Initialize the Anthropic model wrapper.

        Args:
            model_name: Claude model id (e.g. "claude-opus-5").
            api_key: Explicit API key; omit to let the SDK resolve credentials
                from the environment.
            base_url: Custom base URL (e.g. for enterprise proxies);
                None keeps the SDK default.
            max_tokens: Maximum tokens to generate (the ceiling, not a target).
            timeout: Per-request timeout in seconds forwarded to the SDK;
                None keeps the SDK default (10 minutes).
            max_retries: SDK-level retry count for transient failures;
                None keeps the SDK default (2).
            client: Pre-built sync client (dependency injection for tests).
            async_client: Pre-built async client (dependency injection for tests).
        """
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.last_usage: dict[str, int] | None = None
        self.client = (
            client if client is not None else self._build_client(anthropic.Anthropic)
        )
        self._async_client = async_client

    def _build_client(self, cls: type[Any]) -> Any:
        """Construct a sync/async client of `cls`, passing overrides only when given."""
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
    def async_client(self) -> anthropic.AsyncAnthropic:
        """The async SDK client, created lazily since most paths never await."""
        if self._async_client is None:
            self._async_client = self._build_client(anthropic.AsyncAnthropic)
        return self._async_client

    def _request(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        """Build the common Messages API request body."""
        request = {
            "model": self.model_name,
            "max_tokens": kwargs.pop("max_tokens", self.max_tokens),
            "messages": [{"role": "user", "content": prompt}],
        }
        request.update(kwargs)
        return request

    def _result(self, response: Any) -> LLMResult:
        result = LLMResult(
            content=_extract_text(response.content),
            model=self.model_name,
            usage=_usage(response.usage),
        )
        self.last_usage = dict(result.usage)
        return result

    def generate(self, prompt: str, **kwargs: Any) -> LLMResult:
        """Generate a complete response from the Anthropic API."""
        started = time.perf_counter()
        try:
            response = self.client.messages.create(**self._request(prompt, **kwargs))
        except _PROVIDER_ERRORS as e:
            raise _map_error(e) from e
        logger.debug(
            "%s generated %d tokens in %.1fms",
            self.model_name,
            self.last_usage["total_tokens"] if self.last_usage else 0,
            (time.perf_counter() - started) * 1000,
        )
        return self._result(response)

    def stream(self, input_data: str, **kwargs: Any) -> Iterator[str]:
        """Yield response text incrementally via the SDK's streaming helper.

        On completion ``last_usage`` is populated from the stream's final
        message, so streamed calls still report token totals.
        """
        try:
            with self.client.messages.stream(
                **self._request(input_data, **kwargs)
            ) as stream:
                yield from stream.text_stream
                final_message = stream.get_final_message()
        except _PROVIDER_ERRORS as e:
            raise _map_error(e) from e
        self.last_usage = _usage(final_message.usage)
        logger.debug(
            "%s streamed %d tokens", self.model_name, self.last_usage["total_tokens"]
        )

    async def agenerate(self, prompt: str, **kwargs: Any) -> LLMResult:
        """Generate a complete response without blocking the event loop."""
        try:
            response = await self.async_client.messages.create(
                **self._request(prompt, **kwargs)
            )
        except _PROVIDER_ERRORS as e:
            raise _map_error(e) from e
        return self._result(response)

    async def astream(self, input_data: str, **kwargs: Any) -> AsyncIterator[str]:
        """Async streaming counterpart of .stream(), using the native SDK stream."""
        try:
            async with self.async_client.messages.stream(
                **self._request(input_data, **kwargs)
            ) as stream:
                async for chunk in stream.text_stream:
                    yield chunk
                final_message = await stream.get_final_message()
        except _PROVIDER_ERRORS as e:
            raise _map_error(e) from e
        self.last_usage = _usage(final_message.usage)
