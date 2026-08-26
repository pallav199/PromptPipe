"""Streaming must compose through RunnableSequence, not stop at single steps."""

from collections.abc import Iterator
from typing import Any

from promptpipe.core.language_model import LLMResult
from promptpipe.core.runnable import Runnable, RunnableLambda
from promptpipe.models.fake import FakeLLM
from promptpipe.parsers.base import BaseOutputParser


class MultiChunkRunnable(Runnable[str, str]):
    """Emits its input in three chunks so stream-vs-invoke is distinguishable."""

    def invoke(self, input_data: str, **kwargs: Any) -> str:
        return input_data

    def stream(self, input_data: str, **kwargs: Any) -> Iterator[str]:
        third = len(input_data) // 3 or 1
        yield input_data[:third]
        yield input_data[third : 2 * third]
        yield input_data[2 * third :]


class CountingRunnable(Runnable[str, str]):
    """Records how many times invoke ran during a streamed pipeline."""

    def __init__(self):
        self.calls = 0

    def invoke(self, input_data: str, **kwargs: Any) -> str:
        self.calls += 1
        return f"counted:{input_data}"


def test_sequence_streams_the_final_step_incrementally() -> None:
    sequence: Runnable[str, str] = (
        RunnableLambda(lambda text: text.upper()) | MultiChunkRunnable()
    )
    chunks = list(sequence.stream("hello"))

    assert len(chunks) == 3  # streamed, not a single invoke() result
    assert "".join(chunks) == "HELLO"


def test_upstream_step_runs_once_per_streamed_input() -> None:
    counter = CountingRunnable()
    sequence = counter | MultiChunkRunnable()

    chunks = list(sequence.stream("abc"))

    assert counter.calls == 1
    assert "".join(chunks) == "counted:abc"


def test_three_step_chain_yields_one_parsed_item() -> None:
    """prompt | llm | parser: the parser needs the whole LLMResult, so the
    chain streams as a single final item — still identical to .invoke()."""

    class FirstWordParser(BaseOutputParser):
        def parse(self, result: LLMResult) -> str:
            return result.content.split()[0]

    chain = (
        RunnableLambda(lambda text: f"say {text}")
        | FakeLLM(response="streaming works fine")
        | FirstWordParser()
    )

    streamed = list(chain.stream("ducks"))
    assert streamed == [chain.invoke("ducks")]
    assert streamed == ["streaming"]


def test_prompt_llm_chain_streams_words() -> None:
    chain: Runnable[str, str] = RunnableLambda(lambda text: text) | FakeLLM(
        response="one two three four"
    )

    chunks = list(chain.stream("go"))
    assert len(chunks) == 4
    assert "".join(chunks) == "one two three four"


async def test_three_step_chain_astreams_single_parsed_item() -> None:
    """The async mirror of .stream(): parser terminal yields one full item."""

    class FirstWordParser(BaseOutputParser):
        def parse(self, result: LLMResult) -> str:
            return result.content.split()[0]

    chain = FakeLLM(response="async streaming fine") | FirstWordParser()

    streamed = [item async for item in chain.astream("go")]
    assert streamed == ["async"]


async def test_llm_terminal_astreams_words() -> None:
    chain = FakeLLM(response="a b c")

    chunks = [chunk async for chunk in chain.astream("go")]
    assert "".join(chunks) == "a b c"
