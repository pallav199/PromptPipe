import asyncio
import inspect
import logging
import time
import uuid
from abc import abstractmethod
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any, Protocol, TypeVar, runtime_checkable

logger = logging.getLogger(__name__)

InputType_contra = TypeVar("InputType_contra", contravariant=True)
OutputType_co = TypeVar("OutputType_co", covariant=True)

# Sentinel returned by next(iterator, default) when the sync stream is done.
# A private object can never collide with a real chunk. It exists because a
# bare StopIteration crossing an await boundary would be rewritten into a
# RuntimeError (PEP 479), so exhaustion must be signalled by value instead.
_STREAM_DONE = object()


@runtime_checkable
class Runnable(Protocol[InputType_contra, OutputType_co]):
    """The universal composable unit of the framework.

    Every core class (LLM, PromptTemplate, OutputParser, Chain) implements Runnable.
    This interface ensures that components can be seamlessly chained together using
    the pipe operator (|), similar to Unix pipelines.

    The async contract mirrors the sync one: ``ainvoke``/``astream`` must never
    block the event loop on network or CPU-bound work. Components with native
    async backends override them; the defaults here offload to a worker thread.
    """

    @abstractmethod
    def invoke(self, input_data: InputType_contra, **kwargs: Any) -> OutputType_co:
        """Execute the runnable on the provided input data."""
        ...

    def __or__(
        self, other: "Runnable[Any, Any] | Callable[..., Any]"
    ) -> "RunnableSequence[Any, Any]":
        """Overload the pipe operator (|) to compose runnables into a sequence.

        Typed loosely on purpose: variance-carrying generics here make mypy
        infer ``Never`` for chained results, which forces annotations onto
        every pipe expression. ``Any`` keeps composition ergonomic while
        .invoke()/.stream() signatures stay precisely typed.
        """
        return RunnableSequence(self, coerce_runnable(other))

    def stream(self, input_data: InputType_contra, **kwargs: Any) -> Iterator[Any]:
        """Yield incremental outputs for the given input.

        Chunk granularity and type are implementation-specific (an LLM yields
        str tokens; the default here yields one full .invoke() result), so the
        chunk type is deliberately not tied to OutputType.
        """
        yield self.invoke(input_data, **kwargs)

    async def ainvoke(
        self, input_data: InputType_contra, **kwargs: Any
    ) -> OutputType_co:
        """Awaitable variant of .invoke().

        The default implementation offloads the synchronous .invoke() to a
        worker thread so the event loop stays responsive; components with
        native async backends (e.g. async provider SDKs) override this to
        skip the thread hop entirely.
        """
        return await asyncio.to_thread(self.invoke, input_data, **kwargs)

    async def astream(
        self, input_data: InputType_contra, **kwargs: Any
    ) -> AsyncIterator[Any]:
        """Awaitable variant of .stream() with the same chunk granularity.

        The default pulls chunks from the synchronous .stream() inside a
        worker thread, so awaiting never blocks the loop even when only a
        sync streaming backend exists. Native-async streamers override this.
        """
        iterator = self.stream(input_data, **kwargs)
        while True:
            chunk = await asyncio.to_thread(next, iterator, _STREAM_DONE)
            if chunk is _STREAM_DONE:
                break
            yield chunk


class RunnableSequence(Runnable[InputType_contra, OutputType_co]):
    """A sequence of Runnables executed in order.

    The output of the first runnable is passed as the input to the second runnable.
    This class is typically instantiated via the `|` operator on Runnables.
    """

    def __init__(
        self,
        first: Runnable[InputType_contra, Any],
        second: Runnable[Any, OutputType_co],
    ):
        self.first = first
        self.second = second

    def invoke(self, input_data: InputType_contra, **kwargs: Any) -> OutputType_co:
        """Execute the first runnable, then pass its output to the second runnable."""
        if logger.isEnabledFor(logging.DEBUG):
            run_id = uuid.uuid4().hex[:8]
            logger.debug("[%s] step 1 start: %s", run_id, type(self.first).__name__)
            started = time.perf_counter()
            intermediate = self.first.invoke(input_data, **kwargs)
            logger.debug(
                "[%s] step 1 done in %.1fms",
                run_id,
                (time.perf_counter() - started) * 1000,
            )
            logger.debug("[%s] step 2 start: %s", run_id, type(self.second).__name__)
            started = time.perf_counter()
            result = self.second.invoke(intermediate, **kwargs)
            logger.debug(
                "[%s] step 2 done in %.1fms",
                run_id,
                (time.perf_counter() - started) * 1000,
            )
            return result
        intermediate = self.first.invoke(input_data, **kwargs)
        return self.second.invoke(intermediate, **kwargs)

    def stream(self, input_data: InputType_contra, **kwargs: Any) -> Iterator[Any]:
        """Stream the final step while eagerly running everything before it.

        Upstream steps must finish first (a parser can't parse a half-formed
        result), so their .invoke() runs once; only the terminal step streams,
        which is what makes ``prompt | llm | parser`` emit tokens when the LLM
        is last and a single parsed item when a parser is last.
        """
        intermediate = self.first.invoke(input_data, **kwargs)
        yield from self.second.stream(intermediate, **kwargs)

    async def ainvoke(
        self, input_data: InputType_contra, **kwargs: Any
    ) -> OutputType_co:
        """Await both steps in order so no step ever blocks the event loop."""
        intermediate = await self.first.ainvoke(input_data, **kwargs)
        return await self.second.ainvoke(intermediate, **kwargs)

    async def astream(
        self, input_data: InputType_contra, **kwargs: Any
    ) -> AsyncIterator[Any]:
        """Async counterpart of .stream(): upstream awaits once, terminal astreams."""
        intermediate = await self.first.ainvoke(input_data, **kwargs)
        async for chunk in self.second.astream(intermediate, **kwargs):
            yield chunk


class RunnableLambda(Runnable[InputType_contra, OutputType_co]):
    """Adapts a plain function into a Runnable so it can join pipe chains.

    Glue steps are often needed when two components speak different types
    (e.g. a retriever emitting Documents feeding a PromptTemplate expecting a
    dict); wrapping the adapter keeps every link in the chain a Runnable.
    """

    def __init__(self, func: Callable[..., Any]) -> None:
        self.func = func

    def invoke(self, input_data: InputType_contra, **kwargs: Any) -> OutputType_co:
        return self.func(input_data, **kwargs)

    async def ainvoke(
        self, input_data: InputType_contra, **kwargs: Any
    ) -> OutputType_co:
        """Execute the wrapped function asynchronously.

        If the wrapped function is an async coroutine function, it is directly
        awaited on the active event loop. Otherwise, it is offloaded to a
        worker thread via asyncio.to_thread to prevent blocking the event loop.
        """
        if inspect.iscoroutinefunction(self.func):
            return await self.func(input_data, **kwargs)
        return await asyncio.to_thread(self.func, input_data, **kwargs)


def coerce_runnable(value: Any) -> Runnable[Any, Any]:
    """Return value as-is if it is already Runnable-like, else wrap callables."""
    if hasattr(value, "invoke"):
        return value
    if callable(value):
        return RunnableLambda(value)
    raise TypeError(f"Cannot compose {value!r}: expected a Runnable or callable")
