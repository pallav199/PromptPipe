"""Config-driven LLM resolution: swap providers via environment, not code edits."""

import os
from typing import Any


def _load_env() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


from promptpipe.core.exceptions import ConfigurationError
from promptpipe.core.language_model import BaseLanguageModel
from promptpipe.embeddings.base import BaseEmbeddings
from promptpipe.embeddings.fake import FakeEmbeddings
from promptpipe.models.fake import FakeLLM


def create_llm(
    fake: FakeLLM | None = None,
    provider: str | None = None,
    **kwargs: Any,
) -> BaseLanguageModel:
    """Build the LLM backend selected by configuration.

    Resolution order for the provider name: the `provider` argument, then the
    PROMPTPIPE_PROVIDER environment variable, then "fake". This is what lets
    every example run against a real model with no code changes — set
    PROMPTPIPE_PROVIDER=anthropic and ANTHROPIC_API_KEY in .env and rerun.

    Args:
        fake: Optional scripted FakeLLM (or subclass) to use when the resolved
            provider is "fake". Lets examples keep deterministic offline demos
            while remaining provider-agnostic in code.
        provider: Explicit override of PROMPTPIPE_PROVIDER.
        **kwargs: Forwarded to the provider wrapper (e.g. max_tokens).

    Raises:
        ConfigurationError: If the provider is unknown or its API key is unset.
    """
    _load_env()
    resolved = provider if provider is not None else os.getenv("PROMPTPIPE_PROVIDER")
    provider = (resolved or "fake").lower()

    if provider == "fake":
        return fake if fake is not None else FakeLLM()

    # Provider SDKs are optional extras (`pip install promptpipe[anthropic]`),
    # so they are imported only when actually selected — fake mode never needs
    # them installed.
    if provider == "anthropic":
        from promptpipe.models.anthropic import AnthropicChatModel

        _require_key("ANTHROPIC_API_KEY", "anthropic")
        return AnthropicChatModel(api_key=os.environ["ANTHROPIC_API_KEY"], **kwargs)

    if provider == "openai":
        from promptpipe.models.openai import OpenAIChatModel

        _require_key("OPENAI_API_KEY", "openai")
        return OpenAIChatModel(api_key=os.environ["OPENAI_API_KEY"], **kwargs)

    raise ConfigurationError(
        f"Unknown provider {provider!r}: PROMPTPIPE_PROVIDER must be "
        "'fake', 'anthropic', or 'openai'."
    )


def create_embeddings(
    fake: FakeEmbeddings | None = None,
    provider: str | None = None,
    **kwargs: Any,
) -> BaseEmbeddings:
    """Build the embeddings backend selected by configuration.

    Resolution order for the provider name: the `provider` argument, then the
    PROMPTPIPE_EMBEDDINGS_PROVIDER environment variable, then "fake".

    Args:
        fake: Optional scripted FakeEmbeddings (or subclass) to use when the resolved
            provider is "fake". Lets examples keep deterministic offline demos
            while remaining provider-agnostic in code.
        provider: Explicit override of PROMPTPIPE_EMBEDDINGS_PROVIDER.
        **kwargs: Forwarded to the provider wrapper (e.g. model_name, base_url, dim).

    Raises:
        ConfigurationError: If the provider is unknown or its API key is unset.
    """
    _load_env()
    resolved = (
        provider
        if provider is not None
        else os.getenv("PROMPTPIPE_EMBEDDINGS_PROVIDER")
    )
    provider_name = (resolved or "fake").lower()

    if provider_name == "fake":
        return fake if fake is not None else FakeEmbeddings(**kwargs)

    # Provider SDKs are optional extras (`pip install promptpipe[openai]`),
    # so they are imported only when actually selected — fake mode never needs
    # them installed.
    if provider_name == "openai":
        from promptpipe.embeddings.openai import OpenAIEmbeddings

        _require_key("OPENAI_API_KEY", "openai")
        return OpenAIEmbeddings(api_key=os.environ["OPENAI_API_KEY"], **kwargs)

    raise ConfigurationError(
        f"Unknown provider {provider_name!r}: PROMPTPIPE_EMBEDDINGS_PROVIDER must be "
        "'fake' or 'openai'."
    )


def _require_key(env_var: str, provider: str) -> None:
    """Fail loud when a provider's API key is missing from the environment."""
    if not os.getenv(env_var):
        raise ConfigurationError(
            f"Provider {provider!r} selected but {env_var} is not set. "
            f"Add it to your .env file or environment, or use "
            "PROMPTPIPE_PROVIDER=fake for offline runs."
        )
