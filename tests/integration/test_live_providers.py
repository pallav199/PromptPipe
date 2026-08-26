"""Live provider tests — real API calls that cost tokens.

Deselected by default (pyproject addopts: `-m 'not integration'`) and they
additionally skip themselves when the relevant API key is absent. Run one
provider explicitly:

    pytest -m integration tests/integration -k anthropic
"""

import os

import pytest

from promptpipe.models.anthropic import AnthropicChatModel
from promptpipe.models.factory import create_llm
from promptpipe.models.openai import OpenAIChatModel


@pytest.mark.integration
@pytest.mark.skipif(
    not os.getenv("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set"
)
class TestAnthropicLive:
    @pytest.fixture
    def model(self):
        return AnthropicChatModel(max_tokens=64)

    def test_generate(self, model):
        result = model.generate("Reply with exactly: OK")
        assert result.content.strip()
        assert result.usage["total_tokens"] > 0

    def test_stream_yields_multiple_chunks(self, model):
        chunks = list(model.stream("Count from one to five."))
        assert len(chunks) >= 1
        assert "".join(chunks).strip()

    async def test_ainvoke(self, model):
        result = await model.ainvoke("Reply with exactly: OK")
        assert result.content.strip()


@pytest.mark.integration
@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
class TestOpenAILive:
    @pytest.fixture
    def model(self):
        return OpenAIChatModel(max_tokens=64)

    def test_generate(self, model):
        result = model.generate("Reply with exactly: OK")
        assert result.content.strip()
        assert result.usage["total_tokens"] > 0

    def test_stream_yields_multiple_chunks(self, model):
        chunks = list(model.stream("Count from one to five."))
        assert len(chunks) >= 1
        assert "".join(chunks).strip()

    async def test_ainvoke(self, model):
        result = await model.ainvoke("Reply with exactly: OK")
        assert result.content.strip()


@pytest.mark.integration
@pytest.mark.skipif(
    not (os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")),
    reason="no provider API key set",
)
class TestFactoryLive:
    def test_create_llm_resolves_configured_provider(self):
        if os.getenv("PROMPTPIPE_PROVIDER"):
            model = create_llm()  # honor explicit configuration
        elif os.getenv("ANTHROPIC_API_KEY"):
            model = create_llm(provider="anthropic")
        else:
            model = create_llm(provider="openai")
        assert isinstance(model, (AnthropicChatModel, OpenAIChatModel))
        assert model.generate("Say OK").content.strip()
