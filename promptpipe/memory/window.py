"""Sliding-window conversation memory: bounded history for long-running chats."""

import threading
from typing import Any

from promptpipe.memory.base import BaseMemory


class ConversationBufferWindowMemory(BaseMemory):
    """Keep only the most recent ``k`` human/AI exchanges.

    :class:`ConversationBufferMemory` pastes the entire conversation into every
    prompt, so a long chat eventually overflows the model's context window.
    This variant keeps the same storage shape and output format but trims the
    history to the last ``k`` exchanges after every turn — both what is loaded
    into prompts and what is held in memory. Thread-safe like the plain buffer.
    """

    def __init__(
        self,
        k: int = 5,
        memory_key: str = "history",
        input_key: str | None = None,
        output_key: str | None = None,
    ):
        """Initialize the windowed memory buffer.

        Args:
            k: Number of recent human/AI exchanges to retain. Must be >= 1.
            memory_key: The key under which the history is injected into prompts.
            input_key: Optional key to read the user turn from; by default the
                first string value in the inputs dict is used.
            output_key: Optional key to read the assistant turn from; by
                default the first string value in the outputs dict is used.

        Raises:
            ValueError: If ``k`` is smaller than 1.
        """
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.k = k
        self.memory_key = memory_key
        self.input_key = input_key
        self.output_key = output_key
        self._lock = threading.RLock()
        self.chat_memory: list[dict[str, str]] = []

    def _pick(self, mapping: dict[str, Any], preferred: str | None) -> str:
        if preferred is not None:
            return str(mapping.get(preferred, ""))
        return next((v for v in mapping.values() if isinstance(v, str)), "")

    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Format the retained history exactly like the plain buffer does."""
        with self._lock:
            history_str = ""
            for msg in self.chat_memory:
                role = msg.get("role", "")
                content = msg.get("content", "")
                history_str += f"{role}: {content}\n"

        return {self.memory_key: history_str.strip()}

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, Any]) -> None:
        """Record this exchange, then trim to the last ``k`` exchanges."""
        user_input = self._pick(inputs, self.input_key)
        ai_output = self._pick(outputs, self.output_key)

        with self._lock:
            if user_input:
                self.chat_memory.append({"role": "Human", "content": user_input})
            if ai_output:
                self.chat_memory.append({"role": "AI", "content": ai_output})

            # Two stored messages per exchange (human + ai); slice keeps the tail.
            max_messages = 2 * self.k
            if len(self.chat_memory) > max_messages:
                self.chat_memory = self.chat_memory[-max_messages:]

    def clear(self) -> None:
        """Clear the memory buffer."""
        with self._lock:
            self.chat_memory = []
