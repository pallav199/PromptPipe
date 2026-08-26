"""Tests for UsageTracker: token accounting, costs, and thread-safety."""

import threading

from promptpipe.core.language_model import LLMResult
from promptpipe.core.runnable import RunnableLambda
from promptpipe.core.usage import TrackedLanguageModel, UsageTracker
from promptpipe.models.fake import FakeLLM


def _result(prompt: int = 10, completion: int = 5) -> LLMResult:
    return LLMResult(
        content="a",
        usage={
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        },
    )


def test_record_accumulates_from_a_result() -> None:
    tracker = UsageTracker()
    tracker.record(_result())

    assert tracker.totals == {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "calls": 1,
        "cost_usd": 0.0,
    }


def test_wrapped_llm_records_each_call() -> None:
    tracker = UsageTracker()
    llm = tracker.wrap(FakeLLM(response="one two"))

    first = llm.invoke("hello world")
    second = llm.invoke("hello")

    assert first.content == "one two"
    assert tracker.totals["calls"] == 2
    assert tracker.totals["prompt_tokens"] == 3  # 2 + 1 word prompts
    assert tracker.totals["completion_tokens"] == 4  # same response twice
    assert (
        tracker.totals["total_tokens"]
        == first.usage["total_tokens"] + second.usage["total_tokens"]
    )


def test_wrap_composes_mid_pipeline() -> None:
    tracker = UsageTracker()
    tracked = tracker.wrap(FakeLLM(response="answer"))
    chain = RunnableLambda(lambda text: text.strip()) | tracked

    result = chain.invoke("  hi  ")

    assert result.content == "answer"
    assert tracker.totals["calls"] == 1
    assert tracker.totals["prompt_tokens"] == 1  # "hi" is one word


def test_stream_delegates_without_recording_when_no_usage_reported() -> None:
    """FakeLLM exposes no last_usage, so streamed calls contribute nothing."""
    tracker = UsageTracker()
    llm = tracker.wrap(FakeLLM(response="one two three"))

    chunks = list(llm.stream("go"))

    assert "".join(chunks) == "one two three"
    assert tracker.totals["calls"] == 0


class _UsageReportingLLM(FakeLLM):
    """Stands in for real providers: sets last_usage after streaming."""

    def __init__(self):
        super().__init__(response="a b c")
        self.last_usage = None
        self.model_name = "fake-with-usage"

    def stream(self, input_data: str, **kwargs):
        yield from super().stream(input_data, **kwargs)
        self.last_usage = {
            "prompt_tokens": 7,
            "completion_tokens": 3,
            "total_tokens": 10,
        }


def test_stream_records_final_usage_when_provider_reports_it() -> None:
    tracker = UsageTracker()
    llm = tracker.wrap(_UsageReportingLLM())

    list(llm.stream("go"))

    assert tracker.totals["calls"] == 1
    assert tracker.totals["total_tokens"] == 10


async def test_ainvoke_awaits_inner_natively_and_records() -> None:
    tracker = UsageTracker()

    class Inner(FakeLLM):
        async def ainvoke(self, input_data, **kwargs):
            return await super().ainvoke(input_data, **kwargs)

    inner = Inner()
    tracked = TrackedLanguageModel(inner, tracker)
    result = await tracked.ainvoke("hi")

    assert result.content == "This is a fake response."
    assert tracker.totals["calls"] == 1


def test_cost_estimation_with_price_table() -> None:
    tracker = UsageTracker(prices={"gpt-x": {"input": 1.0, "output": 2.0}})
    tracker.record(
        LLMResult(
            content="",
            model="gpt-x",
            usage={"prompt_tokens": 1_000_000, "completion_tokens": 500_000},
        )
    )

    # $1.00 input + $1.00 output
    assert tracker.totals["cost_usd"] == 2.0


def test_unknown_model_contributes_no_cost() -> None:
    tracker = UsageTracker(prices={"known": {"input": 1.0, "output": 1.0}})
    tracker.record(LLMResult(content="", model="unknown", usage=_result().usage))

    assert tracker.totals["cost_usd"] == 0.0
    assert tracker.totals["calls"] == 1


def test_add_usage_tolerates_missing_keys() -> None:
    tracker = UsageTracker()
    tracker.add_usage({})  # provider sent nothing usable

    assert tracker.totals["calls"] == 1
    assert tracker.totals["total_tokens"] == 0


def test_reset_zeroes_everything() -> None:
    tracker = UsageTracker()
    tracker.wrap(FakeLLM()).invoke("hello there")

    tracker.reset()

    assert tracker.totals == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "calls": 0,
        "cost_usd": 0.0,
    }


def test_counters_survive_concurrent_recording() -> None:
    """Parallel .record() calls must not lose updates (read-modify-write race)."""
    tracker = UsageTracker()
    threads = [
        threading.Thread(target=tracker.record, args=(_result(1, 1),))
        for _ in range(50)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert tracker.totals["calls"] == 50
    assert tracker.totals["total_tokens"] == 100
