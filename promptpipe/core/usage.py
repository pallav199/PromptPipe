"""Token usage accounting: lightweight cost observability for pipelines."""

import threading
from collections.abc import AsyncIterator, Iterator
from typing import Any

from promptpipe.core.language_model import LLMResult
from promptpipe.core.runnable import Runnable


class UsageTracker:
    """Accumulates token usage from LLMResults as they flow through the app.

    Thread-safe: counters are guarded by a lock, so one tracker can collect
    across concurrent requests (e.g. threads of a serving loop).

    Three usage styles, composable with each other:

    - ``tracker.record(result)`` on results you already hold;
    - ``tracked_llm = tracker.wrap(llm)`` to instrument a model in place —
      the wrapper is itself a Runnable, so ``prompt | tracked_llm | parser``
      works unchanged while every invocation updates the totals;
    - streaming calls record too when the provider reports final usage
      (``llm.last_usage``), which both bundled providers do.

    Cost estimation is opt-in: pass ``prices`` mapping model id -> per-million
    input/output USD rates and ``totals`` gains a ``cost_usd`` figure.
    """

    def __init__(self, prices: dict[str, dict[str, float]] | None = None) -> None:
        """Initialize the tracker.

        Args:
            prices: Optional cost table keyed by model id, e.g.
                ``{"gpt-4o-mini": {"input": 0.15, "output": 0.60}}`` with rates
                in USD per 1M tokens. Models absent from the table simply
                contribute no cost.
        """
        self.prices = prices or {}
        self._lock = threading.Lock()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.calls = 0
        self.cost_usd = 0.0

    def _price_rate(self, model: str | None) -> tuple[float, float] | None:
        """Look up (input, output) USD-per-1M-token rates for a model."""
        if not model:
            return None
        entry = self.prices.get(model)
        if entry is None:
            return None
        return entry.get("input", 0.0), entry.get("output", 0.0)

    def add_usage(self, usage: dict[str, Any], model: str | None = None) -> None:
        """Add one raw usage dict to the totals.

        Tolerates missing keys (treated as zero) so unusual provider responses
        never crash the accounting path.
        """
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(
            usage.get("total_tokens") or prompt_tokens + completion_tokens
        )
        rate = self._price_rate(model)
        cost = (
            (prompt_tokens / 1_000_000) * rate[0]
            + (completion_tokens / 1_000_000) * rate[1]
            if rate
            else 0.0
        )
        with self._lock:
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.total_tokens += total_tokens
            self.calls += 1
            self.cost_usd += cost

    def record(self, result: LLMResult) -> LLMResult:
        """Add one result's usage to the totals and return it unchanged."""
        self.add_usage(result.usage, model=result.model)
        return result

    @property
    def totals(self) -> dict[str, Any]:
        """Current cumulative usage, including invocation count and cost."""
        with self._lock:
            return {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "calls": self.calls,
                "cost_usd": round(self.cost_usd, 6),
            }

    def reset(self) -> None:
        """Zero all counters (e.g. between requests in a serving loop)."""
        with self._lock:
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self.total_tokens = 0
            self.calls = 0
            self.cost_usd = 0.0

    def wrap(self, llm: Runnable[Any, LLMResult]) -> "TrackedLanguageModel":
        """Return `llm` as a Runnable that reports its usage to this tracker."""
        return TrackedLanguageModel(llm, self)


class TrackedLanguageModel(Runnable[Any, LLMResult]):
    """Runnable wrapper that records every .invoke() result's usage.

    .stream() records as well whenever the inner model exposes a
    ``last_usage`` attribute after the stream completes — the bundled
    providers populate it from the stream's final usage message, so token
    accounting works for streamed calls too. Models that never set it simply
    contribute nothing.
    """

    def __init__(self, inner: Runnable[Any, LLMResult], tracker: UsageTracker) -> None:
        self.inner = inner
        self.tracker = tracker

    def invoke(self, input_data: Any, **kwargs: Any) -> LLMResult:
        return self.tracker.record(self.inner.invoke(input_data, **kwargs))

    async def ainvoke(self, input_data: Any, **kwargs: Any) -> LLMResult:
        # Await the inner model natively instead of inheriting the default,
        # which would run the sync path on a worker thread and lose the
        # provider's non-blocking I/O.
        return self.tracker.record(await self.inner.ainvoke(input_data, **kwargs))

    def stream(self, input_data: Any, **kwargs: Any) -> Iterator[Any]:
        yield from self.inner.stream(input_data, **kwargs)
        usage = getattr(self.inner, "last_usage", None)
        if isinstance(usage, dict) and usage:
            self.tracker.add_usage(usage, model=getattr(self.inner, "model_name", None))

    async def astream(self, input_data: Any, **kwargs: Any) -> AsyncIterator[Any]:
        async for chunk in self.inner.astream(input_data, **kwargs):
            yield chunk
        usage = getattr(self.inner, "last_usage", None)
        if isinstance(usage, dict) and usage:
            self.tracker.add_usage(usage, model=getattr(self.inner, "model_name", None))
