from promptpipe.models.fake import FakeLLM


def test_fake_llm_generation():
    llm = FakeLLM(response="Hello World")
    result = llm.invoke("Say hi")

    assert result.content == "Hello World"
    assert "prompt_tokens" in result.usage
    assert "completion_tokens" in result.usage

    # Test Runnable piping
    from typing import Any

    from promptpipe.core.runnable import Runnable

    class Parser(Runnable):
        def invoke(self, input_data, **kwargs: Any) -> str:
            return input_data.content.upper()

    chain = llm | Parser()
    assert chain.invoke("Say hi") == "HELLO WORLD"


def test_fake_llm_streams_word_by_word():
    llm = FakeLLM(response="One two three.")
    chunks = list(llm.stream("prompt"))

    # Word boundaries preserved: joining the chunks reproduces the response.
    assert "".join(chunks) == "One two three."
    assert len(chunks) == 3


async def test_fake_llm_ainvoke_matches_invoke():
    llm = FakeLLM(response="Hello World")
    result = await llm.ainvoke("Say hi")

    assert result.content == "Hello World"
    assert result.usage["total_tokens"] > 0
