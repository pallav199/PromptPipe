"""Sliding-window conversation memory: bounded history for long-running chats."""

from typing import Any

from promptpipe.memory.buffer import ConversationBufferMemory


class ConversationBufferWindowMemory(ConversationBufferMemory):
    """Keep only the most recent ``k`` human/AI exchanges.

    Inherits buffer storage and prompt formatting from ConversationBufferMemory,
    trimming stored history to the last ``k`` exchanges after every turn.
    """

    def __init__(
        self,
        k: int = 5,
        memory_key: str = "history",
        input_key: str | None = None,
        output_key: str | None = None,
    ):
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        super().__init__(
            memory_key=memory_key,
            input_key=input_key,
            output_key=output_key,
        )
        self.k = k

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, Any]) -> None:
        """Record this exchange, then trim to the last ``k`` exchanges."""
        super().save_context(inputs, outputs)
        with self._lock:
            max_messages = 2 * self.k
            if len(self.chat_memory) > max_messages:
                self.chat_memory = self.chat_memory[-max_messages:]
