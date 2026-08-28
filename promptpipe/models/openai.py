"""OpenAI provider wrapper built directly on the official SDK."""

import logging
import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

import openai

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
    openai.RateLimitError,
    openai.APIStatusError,
    openai.APIConnectionError,
)

_CONTEXT_LENGTH_MARKERS = ("context length", "maximum context", "too many tokens")


def _usage(raw_usage: Any) -> dict[str, int]:
    """Normalize OpenAI usage into the framework's token-stat vocabulary.

    Defensive against providers omitting fields (streaming chunks can carry
    partial usage): missing counters degrade to zero instead of raising.
    """
    prompt = getattr(raw_usage, "prompt_tokens", None) or 0
    completion = getattr(raw_usage, "completion_tokens", None) or 0
    total = getattr(raw_usage, "total_tokens", None) or (int(prompt) + int(completion))
    return {
        "prompt_tokens": int(prompt),
        "completion_tokens": int(completion),
        "total_tokens": int(total),
    }


def _map_error(e: Exception) -> ModelError:
    """Translate an SDK exception into the framework's error taxonomy.

    The mapping encodes retry policy: RateLimit/ProviderUnavailable are safe
    to retry with backoff; Authentication and ContextLength never are.
    """
    if isinstance(e, openai.RateLimitError):
        return RateLimitError(f"OpenAI API rate limited: {e}")
    if isinstance(e, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return AuthenticationError(f"OpenAI authentication failed: {e}")
    message = str(e).lower()
    if isinstance(e, openai.BadRequestError) and any(
        marker in message for marker in _CONTEXT_LENGTH_MARKERS
    ):
        return ContextLengthExceededError(f"OpenAI prompt too long: {e}")
    if isinstance(e, (openai.APIConnectionError, openai.InternalServerError)):
        return ProviderUnavailableError(f"OpenAI API unavailable: {e}")
    return ModelError(f"OpenAI API request failed: {e}")


class OpenAIChatModel(BaseLanguageModel):
    """Wrapper around the OpenAI Chat Completions API.

    Supports sync generation, token streaming (sync and async), and native
    async calls against any OpenAI chat model. Clients are injectable so unit
    tests run fully offline; in production they resolve OPENAI_API_KEY
    automatically via the SDK.

    Requests default to ``max_completion_tokens`` (the current parameter
    name); passing ``max_tokens=`` per call forwards it verbatim as a legacy
    escape hatch for endpoints that predate the rename.

    After any completed call — generate, agenerate, stream, astream — the
    normalized token usage of that call is available as ``self.last_usage``,
    which is what lets :class:`UsageTracker` account for streamed responses.
    """

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int = 16000,
        timeout: float | None = None,
        max_retries: int | None = None,
        capture_stream_usage: bool = True,
        client: openai.OpenAI | None = None,
        async_client: openai.AsyncOpenAI | None = None,
    ):
        """Initialize the OpenAI model wrapper.

        Args:
            model_name: OpenAI model id (e.g. "gpt-4o-mini").
            api_key: Explicit API key; omit to let the SDK resolve it from the
                environment.
            base_url: Custom base URL (e.g. "http://localhost:11434/v1" for Ollama
                or an enterprise proxy); None keeps the SDK default.
            max_tokens: Maximum tokens to generate (the ceiling, not a target),
                sent as ``max_completion_tokens``.
            timeout: Per-request timeout in seconds forwarded to the SDK;
                None keeps the SDK default.
            max_retries: SDK-level retry count for transient failures;
                None keeps the SDK default (2).
            capture_stream_usage: Request per-stream usage via
                ``stream_options={"include_usage": True}``. Disable when
                targeting compatible endpoints that reject stream_options.
            client: Pre-built sync client (dependency injection for tests).
            async_client: Pre-built async client (dependency injection for tests).
        """
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self.capture_stream_usage = capture_stream_usage
        self.last_usage: dict[str, int] | None = None
        # Explicit branches instead of **dict-splatting: the SDK's typed
        # constructor stubs reject unpacked kwargs dicts.
        self.client = (
            client if client is not None else self._build_client(openai.OpenAI)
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
    def async_client(self) -> openai.AsyncOpenAI:
        """The async SDK client, created lazily since most paths never await."""
        if self._async_client is None:
            self._async_client = self._build_client(openai.AsyncOpenAI)
        return self._async_client

    def _request(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        """Build the common Chat Completions request body."""
        request = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
        }
        if "max_tokens" in kwargs:
            # Legacy escape hatch: forward verbatim for endpoints that still
            # speak the old parameter name.
            request["max_tokens"] = kwargs.pop("max_tokens")
        else:
            request["max_completion_tokens"] = kwargs.pop(
                "max_completion_tokens", self.max_tokens
            )
        request.update(kwargs)
        return request

    @staticmethod
    def _extract_text(response: Any) -> str:
        """Pull the assistant text out of the first choice."""
        content = response.choices[0].message.content
        return content if content is not None else ""

    def _result(self, response: Any) -> LLMResult:
        result = LLMResult(
            content=self._extract_text(response),
            model=self.model_name,
            usage=_usage(response.usage),
        )
        self.last_usage = dict(result.usage)
        return result

    def generate(self, prompt: str, **kwargs: Any) -> LLMResult:
        """Generate a complete response from the OpenAI API."""
        started = time.perf_counter()
        try:
            response = self.client.chat.completions.create(
                **self._request(prompt, **kwargs)
            )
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
        """Yield response text incrementally from the streamed completion.

        When ``capture_stream_usage`` is enabled the stream is requested with
        ``include_usage`` so ``last_usage`` reflects the completed call.
        """
        request = self._request(input_data, **kwargs)
        if self.capture_stream_usage:
            request["stream_options"] = {"include_usage": True}
        try:
            response_stream = self.client.chat.completions.create(
                **{**request, "stream": True}
            )
            pending_usage = None
            for event in response_stream:
                event_usage = getattr(event, "usage", None)
                if event_usage is not None:
                    pending_usage = event_usage
                delta = event.choices[0].delta.content if event.choices else None
                if delta:
                    yield delta
        except _PROVIDER_ERRORS as e:
            raise _map_error(e) from e
        self.last_usage = _usage(pending_usage) if pending_usage is not None else None

    async def agenerate(self, prompt: str, **kwargs: Any) -> LLMResult:
        """Generate a complete response without blocking the event loop."""
        try:
            response = await self.async_client.chat.completions.create(
                **self._request(prompt, **kwargs)
            )
        except _PROVIDER_ERRORS as e:
            raise _map_error(e) from e
        return self._result(response)

    async def astream(self, input_data: str, **kwargs: Any) -> AsyncIterator[str]:
        """Async streaming counterpart of .stream(), using the native SDK stream."""
        request = self._request(input_data, **kwargs)
        if self.capture_stream_usage:
            request["stream_options"] = {"include_usage": True}
        try:
            response_stream = await self.async_client.chat.completions.create(
                **{**request, "stream": True}
            )
            pending_usage = None
            async for event in response_stream:
                event_usage = getattr(event, "usage", None)
                if event_usage is not None:
                    pending_usage = event_usage
                delta = event.choices[0].delta.content if event.choices else None
                if delta:
                    yield delta
        except _PROVIDER_ERRORS as e:
            raise _map_error(e) from e
        self.last_usage = _usage(pending_usage) if pending_usage is not None else None
