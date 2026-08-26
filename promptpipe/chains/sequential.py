import logging
from collections.abc import AsyncIterator
from typing import Any

from promptpipe.core.runnable import Runnable
from promptpipe.memory.base import BaseMemory

logger = logging.getLogger(__name__)


class Chain(Runnable[dict[str, Any], dict[str, Any]]):
    """A Chain is a Runnable wrapper that also injects Memory before executing
    the underlying Runnable, and saves the output to Memory afterwards.
    """

    def __init__(
        self,
        runnable: Runnable[Any, Any],
        memory: BaseMemory | None = None,
        output_key: str = "output",
    ):
        """Initialize the chain.

        Args:
            runnable: The underlying runnable sequence (e.g. PromptTemplate | LLM | Parser)
            memory: Optional memory instance to manage conversation state.
            output_key: The key used to wrap the final output in a dict if it isn't one.
        """
        self.runnable = runnable
        self.memory = memory
        self.output_key = output_key

    def _prepare_inputs(self, input_data: dict[str, Any]) -> dict[str, Any]:
        """Copy inputs and inject memory variables, if memory is attached."""
        chain_inputs = input_data.copy()
        if self.memory:
            chain_inputs.update(self.memory.load_memory_variables(chain_inputs))
        return chain_inputs

    def _finalize(self, input_data: dict[str, Any], output: Any) -> dict[str, Any]:
        """Wrap non-dict outputs and persist the exchange to memory."""
        if isinstance(output, dict):
            output_dict = output
        else:
            output_dict = {self.output_key: output}

        if self.memory:
            self.memory.save_context(input_data, output_dict)

        return output_dict

    def invoke(self, input_data: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Execute the chain with memory injection."""
        output = self.runnable.invoke(self._prepare_inputs(input_data), **kwargs)
        return self._finalize(input_data, output)

    async def ainvoke(
        self, input_data: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        """Async execution with memory injection — never blocks the event loop."""
        output = await self.runnable.ainvoke(self._prepare_inputs(input_data), **kwargs)
        return self._finalize(input_data, output)

    async def astream(
        self, input_data: dict[str, Any], **kwargs: Any
    ) -> AsyncIterator[dict[str, Any]]:
        """Await the full chain (memory needs the complete turn), then yield once."""
        result = await self.ainvoke(input_data, **kwargs)
        yield result
