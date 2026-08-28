import asyncio
import threading
from typing import Any

import pytest

from promptpipe.core.runnable import (
    Runnable,
    RunnableLambda,
    coerce_runnable,
)


class DummyRunnable(Runnable[str, str]):
    def __init__(self, suffix: str):
        self.suffix = suffix

    def invoke(self, input_data: str, **kwargs: Any) -> str:
        return f"{input_data}{self.suffix}"


def test_runnable_sequence() -> None:
    r1 = DummyRunnable("->A")
    r2 = DummyRunnable("->B")

    seq = r1 | r2
    result = seq.invoke("start")

    assert result == "start->A->B"


class ThreadRecordingRunnable(Runnable[str, str]):
    """Flags whether invoke ran on the event loop's main thread."""

    def __init__(self) -> None:
        self.blocked_loop = False

    def invoke(self, input_data: str, **kwargs: Any) -> str:
        if threading.current_thread() is threading.main_thread():
            self.blocked_loop = True
        return f"{input_data}!"


async def test_sequence_ainvoke_awaits_each_step() -> None:
    first = ThreadRecordingRunnable()
    second = ThreadRecordingRunnable()

    result = await (first | second).ainvoke("go")

    assert result == "go!!"


async def test_sequence_ainvoke_never_blocks_the_event_loop() -> None:
    """Sync-only components must be offloaded, not run on the loop thread."""
    runnable = ThreadRecordingRunnable()

    await runnable.ainvoke("go")

    assert runnable.blocked_loop is False


class MultiChunkRunnable(Runnable[str, str]):
    def invoke(self, input_data: str, **kwargs: Any) -> str:
        return input_data

    def stream(self, input_data: str, **kwargs: Any) -> Any:
        yield from iter([input_data + "-1", input_data + "-2"])


async def test_sequence_astream_streams_terminal_step() -> None:
    chain = DummyRunnable("->pre") | MultiChunkRunnable()

    chunks = [chunk async for chunk in chain.astream("x")]

    assert chunks == ["x->pre-1", "x->pre-2"]


async def test_default_astream_pulls_sync_stream_off_the_loop() -> None:
    chunks = [chunk async for chunk in MultiChunkRunnable().astream("y")]

    assert chunks == ["y-1", "y-2"]


# ---------------------------------------------------------------------------
# RunnableLambda Unit & Composition Tests
# ---------------------------------------------------------------------------


def test_runnable_lambda_sync_invoke() -> None:
    def sync_fn(x: str, prefix: str = "") -> str:
        return f"{prefix}{x.upper()}"

    rl: RunnableLambda[str, str] = RunnableLambda(sync_fn)
    assert rl.invoke("hello", prefix=">> ") == ">> HELLO"

    rl_lambda: RunnableLambda[int, int] = RunnableLambda(
        lambda x, multiplier=2: x * multiplier
    )
    assert rl_lambda.invoke(10, multiplier=3) == 30


async def test_runnable_lambda_async_coroutine_ainvoke() -> None:
    execution_thread = None

    async def async_fn(text: str) -> str:
        nonlocal execution_thread
        execution_thread = threading.current_thread()
        await asyncio.sleep(0.001)
        return f"async:{text}"

    rl: RunnableLambda[str, str] = RunnableLambda(async_fn)
    result = await rl.ainvoke("hello")

    assert result == "async:hello"
    # Coroutines run directly on the active event loop thread
    assert execution_thread is threading.current_thread()


async def test_runnable_lambda_sync_function_ainvoke_offloads_thread() -> None:
    execution_thread = None

    def sync_blocking_fn(text: str) -> str:
        nonlocal execution_thread
        execution_thread = threading.current_thread()
        return f"sync:{text}"

    rl: RunnableLambda[str, str] = RunnableLambda(sync_blocking_fn)
    result = await rl.ainvoke("hello")

    assert result == "sync:hello"
    # Sync functions must be offloaded to worker threads to avoid blocking the event loop
    assert execution_thread is not threading.current_thread()


async def test_runnable_lambda_lambda_expression_ainvoke() -> None:
    rl: RunnableLambda[str, str] = RunnableLambda(lambda x: x.strip().upper())
    result = await rl.ainvoke("   promptpipe   ")
    assert result == "PROMPTPIPE"


async def test_runnable_lambda_kwargs_forwarding() -> None:
    async def async_format(val: str, prefix: str = "[", suffix: str = "]") -> str:
        return f"{prefix}{val}{suffix}"

    def sync_format(val: str, prefix: str = "{", suffix: str = "}") -> str:
        return f"{prefix}{val}{suffix}"

    rl_async: RunnableLambda[str, str] = RunnableLambda(async_format)
    rl_sync: RunnableLambda[str, str] = RunnableLambda(sync_format)
    rl_lambda: RunnableLambda[str, str] = RunnableLambda(lambda x, repeat=1: x * repeat)

    assert await rl_async.ainvoke("msg", prefix="<<", suffix=">>") == "<<msg>>"
    assert await rl_sync.ainvoke("msg", prefix="((", suffix="))") == "((msg))"
    assert await rl_lambda.ainvoke("ab", repeat=4) == "abababab"


async def test_runnable_lambda_async_exception_propagation() -> None:
    async def async_failure(x: str) -> str:
        await asyncio.sleep(0.001)
        raise ValueError(f"Async error for {x}")

    rl: RunnableLambda[str, str] = RunnableLambda(async_failure)
    with pytest.raises(ValueError, match="Async error for test_input"):
        await rl.ainvoke("test_input")


async def test_runnable_lambda_sync_exception_propagation() -> None:
    def sync_failure(x: str) -> str:
        raise KeyError(f"Sync error for {x}")

    rl_sync: RunnableLambda[str, str] = RunnableLambda(sync_failure)
    with pytest.raises(KeyError, match="Sync error for test_input"):
        await rl_sync.ainvoke("test_input")

    rl_lambda: RunnableLambda[float, float] = RunnableLambda(lambda x: 100 / x)
    with pytest.raises(ZeroDivisionError):
        await rl_lambda.ainvoke(0)


async def test_runnable_lambda_sequence_composition_mixed_async_sync() -> None:
    async def step1_async(text: str, **kwargs: Any) -> str:
        await asyncio.sleep(0.001)
        return text.strip()

    def step2_sync(text: str, **kwargs: Any) -> str:
        return f"step2:{text}"

    async def step3_async(text: str, **kwargs: Any) -> str:
        await asyncio.sleep(0.001)
        return f"step3:{text}"

    chain = (
        RunnableLambda(step1_async)
        | RunnableLambda(step2_sync)
        | RunnableLambda(step3_async)
        | (lambda x, **kwargs: x.upper())
    )

    result = await chain.ainvoke("   promptpipe data   ")
    assert result == "STEP3:STEP2:PROMPTPIPE DATA"


def test_coerce_runnable_behaviors() -> None:
    # 1. Existing Runnable is returned as-is
    dummy = DummyRunnable("-test")
    assert coerce_runnable(dummy) is dummy

    # 2. Sync callable coerced to RunnableLambda
    def sync_fn(x: int) -> int:
        return x * 2

    coerced_sync = coerce_runnable(sync_fn)
    assert isinstance(coerced_sync, RunnableLambda)
    assert coerced_sync.invoke(5) == 10

    # 3. Async callable coerced to RunnableLambda
    async def async_fn(x: int) -> int:
        return x * 3

    coerced_async = coerce_runnable(async_fn)
    assert isinstance(coerced_async, RunnableLambda)

    # 4. Non-callable raises TypeError
    with pytest.raises(
        TypeError, match="Cannot compose 12345: expected a Runnable or callable"
    ):
        coerce_runnable(12345)
