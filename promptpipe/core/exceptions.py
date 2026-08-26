class LLMFrameworkError(Exception):
    """Base exception for the framework.

    All custom exceptions raised by the framework should inherit from this base class,
    allowing users to easily catch framework-specific errors.
    """


class ModelError(LLMFrameworkError):
    """Exception raised for errors during LLM model generation.

    This includes API connection errors, authentication issues, or unexpected
    responses from the provider. Catch this when any provider failure should
    be handled uniformly; catch a subclass to apply targeted policy.
    """


class RateLimitError(ModelError):
    """The provider rejected the request for rate limiting (HTTP 429).

    Retryable — ideally after waiting; pair the retry with backoff and
    respect any retry-after information surfaced in the message.
    """


class ProviderUnavailableError(ModelError):
    """A transient provider-side failure: timeouts, connection errors, 5xx.

    Retryable — the same request may succeed on a later attempt.
    """


class AuthenticationError(ModelError):
    """Credentials were missing, malformed, or rejected (HTTP 401/403).

    Not retryable — fix the API key / permissions before calling again.
    """


class ContextLengthExceededError(ModelError):
    """The prompt exceeded the model's context window.

    Not retryable as-is — shrink the prompt (e.g. trim memory history or
    retrieved context) before resending.
    """


class OutputParsingError(LLMFrameworkError):
    """An LLM response could not be parsed into the expected structure."""

    def __init__(self, message: str, raw_output: str | None = None) -> None:
        super().__init__(message)
        self.raw_output = raw_output


class ConfigurationError(LLMFrameworkError):
    """Exception raised when required configuration is missing or invalid.

    Examples: a provider was selected but its API key is not set, or an
    unknown provider name was given. Raised at construction time so bad
    configuration fails loud instead of deep inside a chain execution.
    """
