"""Offline unit tests for the provider wrappers, using stub SDK clients.

The stubs are duck-typed to the small slice of each SDK the wrapper touches,
so no network access is ever required.
"""

import anthropic
import httpx2
import openai
import pytest

from promptpipe.core.exceptions import (
    AuthenticationError,
    ContextLengthExceededError,
    ModelError,
    ProviderUnavailableError,
    RateLimitError,
)
from promptpipe.models.anthropic import AnthropicChatModel
from promptpipe.models.openai import OpenAIChatModel


def _api_error(provider: str, status: int = 429, message: str = "boom"):
    """Build a realistic SDK error of the given status for whichever provider."""
    module = anthropic if provider == "anthropic" else openai
    response = httpx2.Response(
        status, request=httpx2.Request("POST", f"https://api.{provider}.com")
    )
    if status == 429:
        return module.RateLimitError(message, response=response, body=None)
    if status == 401:
        return module.AuthenticationError(message, response=response, body=None)
    return module.BadRequestError(message, response=response, body=None)


def _connection_error(provider: str = "anthropic"):
    module = anthropic if provider == "anthropic" else openai
    request = httpx2.Request("POST", f"https://api.{provider}.com")
    return module.APIConnectionError(request=request)


class StubAnthropicMessages:
    _DEFAULT_USAGE = type("Usage", (), {"input_tokens": 5, "output_tokens": 2})()

    def __init__(self, usage=_DEFAULT_USAGE):
        self.last_request = None
        self.usage = usage

    def create(self, **kwargs):
        self.last_request = kwargs
        return type(
            "Response",
            (),
            {
                "content": [
                    type("Block", (), {"type": "thinking", "text": ""})(),
                    type("Block", (), {"type": "text", "text": "Hello!"})(),
                ],
                "usage": self.usage,
            },
        )()


class _AnthropicFinalMessage:
    usage = type("Usage", (), {"input_tokens": 3, "output_tokens": 2})()


class _AnthropicStreamCtx:
    """Sync context manager exposing text_stream + get_final_message()."""

    def __enter__(self):
        return type(
            "S",
            (),
            {
                "text_stream": iter(["Hel", "lo", "!"]),
                "get_final_message": lambda self: _AnthropicFinalMessage(),
            },
        )()

    def __exit__(self, *args):
        return False


class StubAnthropicStream:
    def stream(self, **kwargs):
        return _AnthropicStreamCtx()


class _AsyncTextStream:
    def __init__(self, chunks):
        self._chunks = chunks

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


class _AnthropicAsyncStreamCtx:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    @property
    def text_stream(self):
        return _AsyncTextStream(["He", "y"])

    async def get_final_message(self):
        return _AnthropicFinalMessage()


class StubAsyncAnthropicClient:
    def __init__(self, stream_ctx=None):
        self.messages = self
        self._stream_ctx = stream_ctx or _AnthropicAsyncStreamCtx()

    async def create(self, **kwargs):
        return type(
            "Response",
            (),
            {
                "content": [type("Block", (), {"type": "text", "text": "Async hi"})()],
                "usage": type("Usage", (), {"input_tokens": 3, "output_tokens": 2})(),
            },
        )()

    def stream(self, **kwargs):
        return self._stream_ctx


class TestAnthropicChatModel:
    @pytest.fixture
    def model(self):
        messages = StubAnthropicMessages()
        client = type("Client", (), {"messages": messages})()
        client.messages_stream = StubAnthropicStream()
        # Route .messages.stream to the stub context-manager factory.
        client.messages.stream = StubAnthropicStream().stream
        return AnthropicChatModel(
            client=client, async_client=StubAsyncAnthropicClient()
        )

    def test_generate_extracts_text_and_usage(self, model):
        result = model.generate("Hi")
        assert result.content == "Hello!"  # thinking block skipped
        assert result.usage["total_tokens"] == 7

    def test_generate_records_model_and_last_usage(self, model):
        result = model.generate("Hi")
        assert result.model == "claude-opus-5"
        assert model.last_usage == result.usage

    def test_generate_sends_expected_request(self, model):
        model.invoke("Hi there")
        request = model.client.messages.last_request
        assert request["model"] == "claude-opus-5"
        assert request["max_tokens"] == 16000
        assert request["messages"] == [{"role": "user", "content": "Hi there"}]

    def test_generate_respects_per_call_max_tokens(self, model):
        model.generate("Hi", max_tokens=64)
        assert model.client.messages.last_request["max_tokens"] == 64

    def test_missing_usage_degrades_to_zero_not_crash(self):
        messages = StubAnthropicMessages(usage=None)
        client = type("Client", (), {"messages": messages})()
        model = AnthropicChatModel(client=client)
        result = model.generate("Hi")
        assert result.usage == {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    def test_stream_yields_chunks_in_order(self, model):
        assert "".join(model.stream("Hi")) == "Hello!"

    def test_stream_populates_last_usage_from_final_message(self, model):
        list(model.stream("Hi"))
        assert model.last_usage == {
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5,
        }

    async def test_ainvoke_uses_async_client(self, model):
        result = await model.ainvoke("Hi")
        assert result.content == "Async hi"
        assert result.usage["prompt_tokens"] == 3

    async def test_astream_yields_chunks_and_captures_usage(self, model):
        chunks = [chunk async for chunk in model.astream("Hi")]
        assert chunks == ["He", "y"]
        assert model.last_usage["total_tokens"] == 5

    def test_rate_limit_maps_to_framework_type(self, model):
        def boom(**kwargs):
            raise _api_error("anthropic")

        model.client.messages.create = boom
        with pytest.raises(RateLimitError):
            model.generate("Hi")

    def test_auth_error_maps_to_framework_type(self, model):
        def boom(**kwargs):
            raise _api_error("anthropic", status=401)

        model.client.messages.create = boom
        with pytest.raises(AuthenticationError):
            model.generate("Hi")

    def test_context_length_error_maps_to_framework_type(self, model):
        def boom(**kwargs):
            raise _api_error(
                "anthropic", status=400, message="prompt is too long: 9 > 8"
            )

        model.client.messages.create = boom
        with pytest.raises(ContextLengthExceededError):
            model.generate("Hi")

    def test_connection_error_maps_to_provider_unavailable(self, model):
        def boom(**kwargs):
            raise _connection_error("anthropic")

        model.client.messages.create = boom
        with pytest.raises(ProviderUnavailableError):
            model.generate("Hi")

    def test_wrapped_errors_still_subtype_model_error(self, model):
        def boom(**kwargs):
            raise _api_error("anthropic")

        model.client.messages.create = boom
        with pytest.raises(ModelError):
            model.generate("Hi")

    def test_build_client_forwards_resilience_options(self):
        model = AnthropicChatModel(api_key="k", timeout=5.5, max_retries=7)
        built = model._build_client(lambda **options: options)
        assert built == {"api_key": "k", "timeout": 5.5, "max_retries": 7}

    def test_build_client_defaults_when_no_overrides(self):
        model = AnthropicChatModel()
        built = model._build_client(lambda **options: options)
        assert built == {}

    def test_build_client_forwards_base_url(self):
        model = AnthropicChatModel(base_url="https://anthropic.proxy.internal/v1")
        built = model._build_client(lambda **options: options)
        assert built == {"base_url": "https://anthropic.proxy.internal/v1"}

    def test_build_client_forwards_all_options(self):
        model = AnthropicChatModel(
            api_key="sk-ant-test",
            base_url="https://anthropic.proxy.internal/v1",
            timeout=12.5,
            max_retries=5,
        )
        built = model._build_client(lambda **options: options)
        assert built == {
            "api_key": "sk-ant-test",
            "base_url": "https://anthropic.proxy.internal/v1",
            "timeout": 12.5,
            "max_retries": 5,
        }

    def test_async_client_lazy_initialization(self):
        model = AnthropicChatModel(
            api_key="sk-ant-test",
            base_url="https://anthropic.proxy.internal/v1",
        )
        assert model._async_client is None
        created = []

        def stub_build(cls):
            created.append(cls)
            return "stub_async_anthropic"

        model._build_client = stub_build
        client = model.async_client
        assert client == "stub_async_anthropic"
        assert created == [anthropic.AsyncAnthropic]
        # Subsequent access does not rebuild
        assert model.async_client == "stub_async_anthropic"
        assert len(created) == 1


class _StubOpenAICompletions:
    def __init__(self, fail=False):
        self.last_request = None
        self.fail = fail

    def create(self, **kwargs):
        self.last_request = kwargs
        if self.fail:
            raise _api_error("openai")
        if kwargs.get("stream"):
            return self._stream_events(
                with_usage=kwargs.get("stream_options") is not None
            )
        return self._response()

    def _response(self):
        return type(
            "Response",
            (),
            {
                "choices": [
                    type(
                        "Choice", (), {"message": type("M", (), {"content": "Hey"})()}
                    )()
                ],
                "usage": type(
                    "U",
                    (),
                    {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
                )(),
            },
        )()

    @staticmethod
    def _stream_events(with_usage=False):
        def event(text):
            return type(
                "Chunk",
                (),
                {
                    "choices": [
                        type("C", (), {"delta": type("D", (), {"content": text})()})()
                    ],
                    "usage": None,
                },
            )()

        events = [event("He"), event("y")]
        if with_usage:
            # Final usage-only chunk: no choices, carries the token totals.
            events.append(
                type(
                    "Chunk",
                    (),
                    {
                        "choices": [],
                        "usage": type(
                            "U",
                            (),
                            {
                                "prompt_tokens": 6,
                                "completion_tokens": 2,
                                "total_tokens": 8,
                            },
                        )(),
                    },
                )()
            )
        return iter(events)


class _StubAsyncOpenAICompletions:
    async def create(self, **kwargs):
        if kwargs.get("stream"):
            return _AsyncEventStream()
        return type(
            "Response",
            (),
            {
                "choices": [
                    type(
                        "Choice", (), {"message": type("M", (), {"content": "Async"})()}
                    )()
                ],
                "usage": type(
                    "U",
                    (),
                    {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
                )(),
            },
        )()


class _AsyncEventStream:
    def __aiter__(self):
        return self

    async def __anext__(self):
        if not hasattr(self, "_left"):
            self._left = ["A", "B"]
        if not self._left:
            raise StopAsyncIteration
        text = self._left.pop(0)
        return type(
            "Chunk",
            (),
            {
                "choices": [
                    type("C", (), {"delta": type("D", (), {"content": text})()})()
                ],
                "usage": None,
            },
        )()


class TestOpenAIChatModel:
    @pytest.fixture
    def model(self):
        completions = _StubOpenAICompletions()
        client = type(
            "Client", (), {"chat": type("Chat", (), {"completions": completions})()}
        )
        return OpenAIChatModel(
            client=client,
            async_client=type(
                "AsyncClient",
                (),
                {
                    "chat": type(
                        "Chat", (), {"completions": _StubAsyncOpenAICompletions()}
                    )()
                },
            )(),
        )

    def test_generate_extracts_text_and_usage(self, model):
        result = model.generate("Hi")
        assert result.content == "Hey"
        assert result.usage == {
            "prompt_tokens": 4,
            "completion_tokens": 1,
            "total_tokens": 5,
        }

    def test_generate_sets_model_name(self, model):
        assert model.generate("Hi").model == "gpt-4o-mini"

    def test_generate_sends_max_completion_tokens_by_default(self, model):
        model.generate("Hi there")
        request = model.client.chat.completions.last_request
        assert request["model"] == "gpt-4o-mini"
        assert request["max_completion_tokens"] == 16000
        assert "max_tokens" not in request
        assert "stream" not in request
        assert request["messages"] == [{"role": "user", "content": "Hi there"}]

    def test_legacy_max_tokens_kwarg_forwards_verbatim(self, model):
        model.generate("Hi", max_tokens=64)
        request = model.client.chat.completions.last_request
        assert request["max_tokens"] == 64
        assert "max_completion_tokens" not in request

    def test_per_call_max_completion_tokens(self, model):
        model.generate("Hi", max_completion_tokens=32)
        assert model.client.chat.completions.last_request["max_completion_tokens"] == 32

    def test_stream_skips_empty_deltas_and_captures_usage(self, model):
        chunks = list(model.stream("Hi"))
        assert chunks == ["He", "y"]
        assert model.last_usage == {
            "prompt_tokens": 6,
            "completion_tokens": 2,
            "total_tokens": 8,
        }
        assert model.client.chat.completions.last_request["stream_options"] == {
            "include_usage": True
        }

    def test_capture_stream_usage_can_be_disabled(self):
        completions = _StubOpenAICompletions()
        client = type(
            "Client", (), {"chat": type("Chat", (), {"completions": completions})()}
        )
        model = OpenAIChatModel(client=client, capture_stream_usage=False)

        chunks = list(model.stream("Hi"))

        assert chunks == ["He", "y"]
        assert "stream_options" not in completions.last_request
        assert model.last_usage is None

    async def test_ainvoke_uses_async_client(self, model):
        result = await model.ainvoke("Hi")
        assert result.content == "Async"

    async def test_astream_yields_chunks(self, model):
        chunks = [chunk async for chunk in model.astream("Hi")]
        assert chunks == ["A", "B"]

    def test_rate_limit_maps_to_framework_type(self, model):
        model.client.chat.completions.fail = True
        with pytest.raises(RateLimitError):
            model.generate("Hi")

    def test_auth_error_maps_to_framework_type(self):
        completions = _StubOpenAICompletions()

        def auth_fail(**kwargs):
            raise _api_error("openai", status=401)

        completions.create = auth_fail
        client = type(
            "Client", (), {"chat": type("Chat", (), {"completions": completions})()}
        )
        model = OpenAIChatModel(client=client)
        with pytest.raises(AuthenticationError):
            model.generate("Hi")

    def test_context_length_error_maps_to_framework_type(self):
        completions = _StubOpenAICompletions()

        def long_fail(**kwargs):
            raise _api_error(
                "openai", status=400, message="maximum context length exceeded"
            )

        completions.create = long_fail
        client = type(
            "Client", (), {"chat": type("Chat", (), {"completions": completions})()}
        )
        model = OpenAIChatModel(client=client)
        with pytest.raises(ContextLengthExceededError):
            model.generate("Hi")

    def test_connection_error_maps_to_provider_unavailable(self):
        completions = _StubOpenAICompletions()

        def conn_fail(**kwargs):
            raise _connection_error("openai")

        completions.create = conn_fail
        client = type(
            "Client", (), {"chat": type("Chat", (), {"completions": completions})()}
        )
        model = OpenAIChatModel(client=client)
        with pytest.raises(ProviderUnavailableError):
            model.generate("Hi")

    def test_build_client_defaults_when_no_overrides(self):
        model = OpenAIChatModel()
        built = model._build_client(lambda **options: options)
        assert built == {}

    def test_build_client_forwards_base_url(self):
        model = OpenAIChatModel(base_url="http://localhost:11434/v1")
        built = model._build_client(lambda **options: options)
        assert built == {"base_url": "http://localhost:11434/v1"}

    def test_build_client_forwards_all_options(self):
        model = OpenAIChatModel(
            api_key="sk-test",
            base_url="http://localhost:11434/v1",
            timeout=30.0,
            max_retries=4,
        )
        built = model._build_client(lambda **options: options)
        assert built == {
            "api_key": "sk-test",
            "base_url": "http://localhost:11434/v1",
            "timeout": 30.0,
            "max_retries": 4,
        }

    def test_async_client_lazy_initialization(self):
        model = OpenAIChatModel(
            api_key="sk-test",
            base_url="http://localhost:11434/v1",
        )
        assert model._async_client is None
        created = []

        def stub_build(cls):
            created.append(cls)
            return "stub_async_openai"

        model._build_client = stub_build
        client = model.async_client
        assert client == "stub_async_openai"
        assert created == [openai.AsyncOpenAI]
        assert model.async_client == "stub_async_openai"
        assert len(created) == 1


class TestDefaults:
    def test_anthropic_default_model_is_current(self):
        assert AnthropicChatModel.__init__.__defaults__[0] == "claude-opus-5"

    def test_openai_default_max_tokens_not_lowball(self):
        defaults = OpenAIChatModel.__init__.__defaults__
        assert any(isinstance(d, int) and d >= 16000 for d in defaults)
