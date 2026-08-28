"""Offline unit tests for OpenAIEmbeddings using duck-typed stubs."""

from typing import Any

import httpx2
import openai
import pytest

from promptpipe.core.exceptions import (
    AuthenticationError,
    ContextLengthExceededError,
    LLMFrameworkError,
    ModelError,
    ProviderUnavailableError,
    RateLimitError,
)
from promptpipe.core.runnable import Runnable
from promptpipe.embeddings.base import BaseEmbeddings
from promptpipe.embeddings.openai import OpenAIEmbeddings


def _api_error(status: int = 429, message: str = "boom") -> Exception:
    """Build a realistic OpenAI SDK error of the given HTTP status code."""
    response = httpx2.Response(
        status, request=httpx2.Request("POST", "https://api.openai.com/v1/embeddings")
    )
    if status == 401:
        return openai.AuthenticationError(message, response=response, body=None)
    if status == 403:
        return openai.PermissionDeniedError(message, response=response, body=None)
    if status == 429:
        return openai.RateLimitError(message, response=response, body=None)
    if status == 500:
        return openai.InternalServerError(message, response=response, body=None)
    if status == 400:
        return openai.BadRequestError(message, response=response, body=None)
    return openai.APIStatusError(message, response=response, body=None)


def _connection_error() -> openai.APIConnectionError:
    """Build a realistic OpenAI APIConnectionError."""
    request = httpx2.Request("POST", "https://api.openai.com/v1/embeddings")
    return openai.APIConnectionError(request=request)


class _StubEmbeddingData:
    def __init__(self, index: int, embedding: list[float]):
        self.index = index
        self.embedding = embedding


class _StubEmbeddingsResponse:
    def __init__(
        self,
        data: list[_StubEmbeddingData],
        model: str = "text-embedding-3-small",
    ):
        self.data = data
        self.model = model


class _StubEmbeddingsEndpoint:
    """Sync endpoint stub recording calls and returning indexed embedding items."""

    def __init__(
        self,
        dim: int = 4,
        error: Exception | None = None,
        reverse_order: bool = True,
    ):
        self.dim = dim
        self.error = error
        self.reverse_order = reverse_order
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> _StubEmbeddingsResponse:
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        input_data = kwargs.get("input", [])
        if isinstance(input_data, str):
            input_data = [input_data]
        items = [
            _StubEmbeddingData(
                index=i,
                embedding=[float(i + 1)] * self.dim,
            )
            for i in range(len(input_data))
        ]
        # Return reversed items if reverse_order=True to verify index sorting in caller
        data = list(reversed(items)) if self.reverse_order else items
        return _StubEmbeddingsResponse(
            data=data, model=kwargs.get("model", "text-embedding-3-small")
        )


class _StubAsyncEmbeddingsEndpoint:
    """Async endpoint stub recording calls and returning indexed embedding items."""

    def __init__(
        self,
        dim: int = 4,
        error: Exception | None = None,
        reverse_order: bool = True,
    ):
        self.dim = dim
        self.error = error
        self.reverse_order = reverse_order
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> _StubEmbeddingsResponse:
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        input_data = kwargs.get("input", [])
        if isinstance(input_data, str):
            input_data = [input_data]
        items = [
            _StubEmbeddingData(
                index=i,
                embedding=[float(i + 1)] * self.dim,
            )
            for i in range(len(input_data))
        ]
        data = list(reversed(items)) if self.reverse_order else items
        return _StubEmbeddingsResponse(
            data=data, model=kwargs.get("model", "text-embedding-3-small")
        )


class _StubOpenAIClient:
    """Duck-typed sync OpenAI SDK client."""

    def __init__(self, endpoint: _StubEmbeddingsEndpoint | None = None):
        self.embeddings = endpoint or _StubEmbeddingsEndpoint()


class _StubAsyncOpenAIClient:
    """Duck-typed async OpenAI SDK client."""

    def __init__(self, endpoint: _StubAsyncEmbeddingsEndpoint | None = None):
        self.embeddings = endpoint or _StubAsyncEmbeddingsEndpoint()


class TestOpenAIEmbeddingsInitialization:
    def test_subclass_hierarchy(self):
        endpoint = _StubEmbeddingsEndpoint()
        emb = OpenAIEmbeddings(client=_StubOpenAIClient(endpoint))
        assert isinstance(emb, BaseEmbeddings)
        assert isinstance(emb, Runnable)

    def test_default_model_name(self):
        endpoint = _StubEmbeddingsEndpoint()
        emb = OpenAIEmbeddings(client=_StubOpenAIClient(endpoint))
        assert emb.model_name == "text-embedding-3-small"

    def test_custom_model_name(self):
        endpoint = _StubEmbeddingsEndpoint()
        emb = OpenAIEmbeddings(
            model_name="text-embedding-3-large", client=_StubOpenAIClient(endpoint)
        )
        assert emb.model_name == "text-embedding-3-large"

    def test_build_client_defaults(self):
        emb = OpenAIEmbeddings()
        built = emb._build_client(lambda **options: options)
        assert built == {}

    def test_build_client_forwards_base_url(self):
        emb = OpenAIEmbeddings(base_url="http://localhost:11434/v1")
        built = emb._build_client(lambda **options: options)
        assert built == {"base_url": "http://localhost:11434/v1"}

    def test_build_client_forwards_all_options(self):
        emb = OpenAIEmbeddings(
            api_key="sk-test",
            base_url="http://localhost:11434/v1",
            timeout=15.0,
            max_retries=5,
        )
        built = emb._build_client(lambda **options: options)
        assert built == {
            "api_key": "sk-test",
            "base_url": "http://localhost:11434/v1",
            "timeout": 15.0,
            "max_retries": 5,
        }

    def test_lazy_async_client_initialization(self):
        emb = OpenAIEmbeddings(api_key="sk-test")
        assert emb._async_client is None
        async_cli = emb.async_client
        assert isinstance(async_cli, openai.AsyncOpenAI)
        assert emb._async_client is async_cli
        # Second access should return the cached instance
        assert emb.async_client is async_cli

    def test_custom_client_and_async_client_injection(self):
        sync_ep = _StubEmbeddingsEndpoint()
        async_ep = _StubAsyncEmbeddingsEndpoint()
        sync_cli = _StubOpenAIClient(sync_ep)
        async_cli = _StubAsyncOpenAIClient(async_ep)

        emb = OpenAIEmbeddings(client=sync_cli, async_client=async_cli)
        assert emb.client is sync_cli
        assert emb.async_client is async_cli


class TestOpenAIEmbeddingsSync:
    @pytest.fixture
    def endpoint(self):
        return _StubEmbeddingsEndpoint(dim=4)

    @pytest.fixture
    def emb(self, endpoint):
        return OpenAIEmbeddings(client=_StubOpenAIClient(endpoint))

    def test_embed_documents_empty(self, emb, endpoint):
        assert emb.embed_documents([]) == []
        assert len(endpoint.calls) == 0

    def test_embed_documents_single(self, emb, endpoint):
        vectors = emb.embed_documents(["single document"])
        assert len(vectors) == 1
        assert vectors[0] == [1.0, 1.0, 1.0, 1.0]
        assert len(endpoint.calls) == 1
        assert endpoint.calls[0]["input"] == ["single document"]
        assert endpoint.calls[0]["model"] == "text-embedding-3-small"

    def test_embed_documents_sorting(self, emb, endpoint):
        # The stub returns items in reverse order. OpenAIEmbeddings must sort by index.
        vectors = emb.embed_documents(["doc 0", "doc 1", "doc 2"])
        assert len(vectors) == 3
        assert vectors[0] == [1.0, 1.0, 1.0, 1.0]
        assert vectors[1] == [2.0, 2.0, 2.0, 2.0]
        assert vectors[2] == [3.0, 3.0, 3.0, 3.0]

    def test_embed_query(self, emb, endpoint):
        vec = emb.embed_query("query text")
        assert vec == [1.0, 1.0, 1.0, 1.0]
        assert len(endpoint.calls) == 1
        assert endpoint.calls[0]["input"] == ["query text"]

    def test_invoke_delegates_to_embed_documents(self, emb, endpoint):
        vectors = emb.invoke(["doc A", "doc B"])
        assert len(vectors) == 2
        assert len(endpoint.calls) == 1
        assert endpoint.calls[0]["input"] == ["doc A", "doc B"]

    def test_batch_chunking_exact_2048(self, emb, endpoint):
        texts = [f"text_{i}" for i in range(2048)]
        vectors = emb.embed_documents(texts)
        assert len(vectors) == 2048
        assert len(endpoint.calls) == 1
        assert len(endpoint.calls[0]["input"]) == 2048

    def test_batch_chunking_exceeding_2048_items_2049(self, emb, endpoint):
        texts = [f"text_{i}" for i in range(2049)]
        vectors = emb.embed_documents(texts)
        assert len(vectors) == 2049
        assert len(endpoint.calls) == 2
        assert len(endpoint.calls[0]["input"]) == 2048
        assert len(endpoint.calls[1]["input"]) == 1

    def test_batch_chunking_large_5000_items(self, emb, endpoint):
        texts = [f"text_{i}" for i in range(5000)]
        vectors = emb.embed_documents(texts)
        assert len(vectors) == 5000
        assert len(endpoint.calls) == 3
        assert len(endpoint.calls[0]["input"]) == 2048
        assert len(endpoint.calls[1]["input"]) == 2048
        assert len(endpoint.calls[2]["input"]) == 904


class TestOpenAIEmbeddingsAsync:
    @pytest.fixture
    def async_endpoint(self):
        return _StubAsyncEmbeddingsEndpoint(dim=4)

    @pytest.fixture
    def aemb(self, async_endpoint):
        return OpenAIEmbeddings(async_client=_StubAsyncOpenAIClient(async_endpoint))

    async def test_aembed_documents_empty(self, aemb, async_endpoint):
        assert await aemb.aembed_documents([]) == []
        assert len(async_endpoint.calls) == 0

    async def test_aembed_documents_single(self, aemb, async_endpoint):
        vectors = await aemb.aembed_documents(["single async doc"])
        assert len(vectors) == 1
        assert vectors[0] == [1.0, 1.0, 1.0, 1.0]
        assert len(async_endpoint.calls) == 1
        assert async_endpoint.calls[0]["input"] == ["single async doc"]

    async def test_aembed_documents_sorting(self, aemb, async_endpoint):
        vectors = await aemb.aembed_documents(["doc 0", "doc 1", "doc 2"])
        assert len(vectors) == 3
        assert vectors[0] == [1.0, 1.0, 1.0, 1.0]
        assert vectors[1] == [2.0, 2.0, 2.0, 2.0]
        assert vectors[2] == [3.0, 3.0, 3.0, 3.0]

    async def test_aembed_query(self, aemb, async_endpoint):
        vec = await aemb.aembed_query("async query text")
        assert vec == [1.0, 1.0, 1.0, 1.0]
        assert len(async_endpoint.calls) == 1
        assert async_endpoint.calls[0]["input"] == ["async query text"]

    async def test_ainvoke_delegates_to_aembed_documents(self, aemb, async_endpoint):
        vectors = await aemb.ainvoke(["doc A", "doc B"])
        assert len(vectors) == 2
        assert len(async_endpoint.calls) == 1

    async def test_aembed_documents_batch_chunking_2049(self, aemb, async_endpoint):
        texts = [f"text_{i}" for i in range(2049)]
        vectors = await aemb.aembed_documents(texts)
        assert len(vectors) == 2049
        assert len(async_endpoint.calls) == 2
        assert len(async_endpoint.calls[0]["input"]) == 2048
        assert len(async_endpoint.calls[1]["input"]) == 1

    async def test_aembed_documents_batch_chunking_5000(self, aemb, async_endpoint):
        texts = [f"text_{i}" for i in range(5000)]
        vectors = await aemb.aembed_documents(texts)
        assert len(vectors) == 5000
        assert len(async_endpoint.calls) == 3
        assert len(async_endpoint.calls[0]["input"]) == 2048
        assert len(async_endpoint.calls[1]["input"]) == 2048
        assert len(async_endpoint.calls[2]["input"]) == 904


class _StubSyncOnlyEmbeddings(BaseEmbeddings):
    """Custom subclass testing default BaseEmbeddings async fallbacks."""

    def __init__(self):
        self.doc_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_calls.append(texts)
        return [[float(len(t))] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return [float(len(text))]


class TestBaseEmbeddingsAsyncFallbacks:
    async def test_aembed_documents_fallback(self):
        emb = _StubSyncOnlyEmbeddings()
        vectors = await emb.aembed_documents(["hello", "world!"])
        assert vectors == [[5.0], [6.0]]
        assert emb.doc_calls == [["hello", "world!"]]

    async def test_aembed_query_fallback(self):
        emb = _StubSyncOnlyEmbeddings()
        vector = await emb.aembed_query("testing")
        assert vector == [7.0]
        assert emb.query_calls == ["testing"]

    async def test_ainvoke_fallback(self):
        emb = _StubSyncOnlyEmbeddings()
        vectors = await emb.ainvoke(["abc"])
        assert vectors == [[3.0]]
        assert emb.doc_calls == [["abc"]]


class TestOpenAIEmbeddingsErrorMapping:
    def test_authentication_error_mapping(self):
        endpoint = _StubEmbeddingsEndpoint(
            error=_api_error(status=401, message="invalid key")
        )
        emb = OpenAIEmbeddings(client=_StubOpenAIClient(endpoint))
        with pytest.raises(
            AuthenticationError, match="OpenAI authentication failed"
        ) as exc_info:
            emb.embed_documents(["doc"])
        assert isinstance(exc_info.value, ModelError)
        assert isinstance(exc_info.value, LLMFrameworkError)

    def test_permission_denied_error_mapping(self):
        endpoint = _StubEmbeddingsEndpoint(
            error=_api_error(status=403, message="forbidden")
        )
        emb = OpenAIEmbeddings(client=_StubOpenAIClient(endpoint))
        with pytest.raises(AuthenticationError, match="OpenAI authentication failed"):
            emb.embed_documents(["doc"])

    def test_rate_limit_error_mapping(self):
        endpoint = _StubEmbeddingsEndpoint(
            error=_api_error(status=429, message="rate limit exceeded")
        )
        emb = OpenAIEmbeddings(client=_StubOpenAIClient(endpoint))
        with pytest.raises(RateLimitError, match="OpenAI API rate limited"):
            emb.embed_documents(["doc"])

    def test_context_length_error_mapping_context_length(self):
        endpoint = _StubEmbeddingsEndpoint(
            error=_api_error(status=400, message="context length exceeded")
        )
        emb = OpenAIEmbeddings(client=_StubOpenAIClient(endpoint))
        with pytest.raises(ContextLengthExceededError, match="OpenAI input too long"):
            emb.embed_documents(["doc"])

    def test_context_length_error_mapping_maximum_context(self):
        endpoint = _StubEmbeddingsEndpoint(
            error=_api_error(status=400, message="maximum context exceeded: 8192")
        )
        emb = OpenAIEmbeddings(client=_StubOpenAIClient(endpoint))
        with pytest.raises(ContextLengthExceededError, match="OpenAI input too long"):
            emb.embed_documents(["doc"])

    def test_context_length_error_mapping_too_many_tokens(self):
        endpoint = _StubEmbeddingsEndpoint(
            error=_api_error(status=400, message="too many tokens in input batch")
        )
        emb = OpenAIEmbeddings(client=_StubOpenAIClient(endpoint))
        with pytest.raises(ContextLengthExceededError, match="OpenAI input too long"):
            emb.embed_documents(["doc"])

    def test_bad_request_generic_error_mapping(self):
        endpoint = _StubEmbeddingsEndpoint(
            error=_api_error(status=400, message="invalid dimensions parameter")
        )
        emb = OpenAIEmbeddings(client=_StubOpenAIClient(endpoint))
        with pytest.raises(ModelError, match="OpenAI API request failed") as exc_info:
            emb.embed_documents(["doc"])
        assert not isinstance(exc_info.value, ContextLengthExceededError)

    def test_connection_error_mapping(self):
        endpoint = _StubEmbeddingsEndpoint(error=_connection_error())
        emb = OpenAIEmbeddings(client=_StubOpenAIClient(endpoint))
        with pytest.raises(ProviderUnavailableError, match="OpenAI API unavailable"):
            emb.embed_documents(["doc"])

    def test_internal_server_error_mapping(self):
        endpoint = _StubEmbeddingsEndpoint(
            error=_api_error(status=500, message="server crashed")
        )
        emb = OpenAIEmbeddings(client=_StubOpenAIClient(endpoint))
        with pytest.raises(ProviderUnavailableError, match="OpenAI API unavailable"):
            emb.embed_documents(["doc"])

    def test_generic_api_status_error_mapping(self):
        endpoint = _StubEmbeddingsEndpoint(
            error=_api_error(status=502, message="bad gateway")
        )
        emb = OpenAIEmbeddings(client=_StubOpenAIClient(endpoint))
        with pytest.raises(ModelError, match="OpenAI API request failed"):
            emb.embed_documents(["doc"])

    def test_generic_openai_error_mapping(self):
        endpoint = _StubEmbeddingsEndpoint(
            error=openai.OpenAIError("generic base sdk failure")
        )
        emb = OpenAIEmbeddings(client=_StubOpenAIClient(endpoint))
        with pytest.raises(ModelError, match="OpenAI API request failed"):
            emb.embed_documents(["doc"])

    async def test_async_error_mapping_rate_limit(self):
        async_ep = _StubAsyncEmbeddingsEndpoint(
            error=_api_error(status=429, message="async rate limited")
        )
        aemb = OpenAIEmbeddings(async_client=_StubAsyncOpenAIClient(async_ep))
        with pytest.raises(RateLimitError):
            await aemb.aembed_documents(["doc"])

    async def test_async_error_mapping_auth_error(self):
        async_ep = _StubAsyncEmbeddingsEndpoint(
            error=_api_error(status=401, message="async unauthenticated")
        )
        aemb = OpenAIEmbeddings(async_client=_StubAsyncOpenAIClient(async_ep))
        with pytest.raises(AuthenticationError):
            await aemb.aembed_documents(["doc"])

    async def test_async_error_mapping_connection_error(self):
        async_ep = _StubAsyncEmbeddingsEndpoint(error=_connection_error())
        aemb = OpenAIEmbeddings(async_client=_StubAsyncOpenAIClient(async_ep))
        with pytest.raises(ProviderUnavailableError):
            await aemb.aembed_documents(["doc"])

    async def test_async_error_mapping_context_length(self):
        async_ep = _StubAsyncEmbeddingsEndpoint(
            error=_api_error(status=400, message="maximum context length exceeded")
        )
        aemb = OpenAIEmbeddings(async_client=_StubAsyncOpenAIClient(async_ep))
        with pytest.raises(ContextLengthExceededError):
            await aemb.aembed_documents(["doc"])

    async def test_async_error_mapping_generic(self):
        async_ep = _StubAsyncEmbeddingsEndpoint(
            error=openai.OpenAIError("async unexpected error")
        )
        aemb = OpenAIEmbeddings(async_client=_StubAsyncOpenAIClient(async_ep))
        with pytest.raises(ModelError):
            await aemb.aembed_documents(["doc"])
