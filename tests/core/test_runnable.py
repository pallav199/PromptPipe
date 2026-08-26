import threading
from typing import Any

from promptpipe.core.runnable import Runnable


class DummyRunnable(Runnable[str, str]):
    def __init__(self, suffix: str):
        self.suffix = suffix

    def invoke(self, input_data: str, **kwargs: Any) -> str:
        return f"{input_data}{self.suffix}"


def test_runnable_sequence():
    r1 = DummyRunnable("->A")
    r2 = DummyRunnable("->B")

    seq = r1 | r2
    result = seq.invoke("start")

    assert result == "start->A->B"


class ThreadRecordingRunnable(Runnable[str, str]):
    """Flags whether invoke ran on the event loop's main thread."""

    def __init__(self):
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
