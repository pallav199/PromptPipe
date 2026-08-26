import pytest

from promptpipe.core.exceptions import ConfigurationError
from promptpipe.models.anthropic import AnthropicChatModel
from promptpipe.models.factory import create_llm
from promptpipe.models.fake import FakeLLM
from promptpipe.models.openai import OpenAIChatModel


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Keep PROMPTPIPE_* and key vars from the developer's environment leaking in."""
    for var in [
        "PROMPTPIPE_PROVIDER",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
    ]:
        monkeypatch.delenv(var, raising=False)


class TestCreateLLM:
    def test_defaults_to_fake(self):
        assert isinstance(create_llm(), FakeLLM)

    def test_returns_supplied_scripted_fake(self):
        scripted = FakeLLM(response="scripted")
        assert create_llm(fake=scripted) is scripted

    def test_explicit_provider_argument_wins_over_env(self, monkeypatch):
        monkeypatch.setenv("PROMPTPIPE_PROVIDER", "fake")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        assert isinstance(create_llm(provider="anthropic"), AnthropicChatModel)

    def test_anthropic_selected_via_env(self, monkeypatch):
        monkeypatch.setenv("PROMPTPIPE_PROVIDER", "anthropic")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        model = create_llm()
        assert isinstance(model, AnthropicChatModel)
        assert model.api_key == "sk-test"

    def test_openai_selected_via_env(self, monkeypatch):
        monkeypatch.setenv("PROMPTPIPE_PROVIDER", "openai")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        model = create_llm()
        assert isinstance(model, OpenAIChatModel)
        assert model.api_key == "sk-test"

    def test_missing_anthropic_key_fails_loud(self, monkeypatch):
        monkeypatch.setenv("PROMPTPIPE_PROVIDER", "anthropic")
        with pytest.raises(ConfigurationError, match="ANTHROPIC_API_KEY"):
            create_llm()

    def test_missing_openai_key_fails_loud(self, monkeypatch):
        monkeypatch.setenv("PROMPTPIPE_PROVIDER", "openai")
        with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
            create_llm()

    def test_unknown_provider_fails_loud(self):
        with pytest.raises(ConfigurationError, match="Unknown provider"):
            create_llm(provider="not-a-real-provider")

    def test_kwargs_forwarded_to_wrapper(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        model = create_llm(provider="openai", max_tokens=256)
        assert model.max_tokens == 256

    def test_provider_name_is_case_insensitive(self, monkeypatch):
        monkeypatch.setenv("PROMPTPIPE_PROVIDER", "ANTHROPIC")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
        assert isinstance(create_llm(), AnthropicChatModel)
