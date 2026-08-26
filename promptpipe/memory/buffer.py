import threading
from typing import Any

from promptpipe.memory.base import BaseMemory


class ConversationBufferMemory(BaseMemory):
    """A simple memory buffer that keeps the entire conversation history.

    Thread-safe: concurrent turns serialize on an internal lock rather than
    corrupting the shared history list.
    """

    def __init__(
        self,
        memory_key: str = "history",
        input_key: str | None = None,
        output_key: str | None = None,
    ):
        """Initialize the memory buffer.

        Args:
            memory_key: The key under which the history is injected into prompts.
            input_key: Optional key to read the user turn from; by default the
                first string value in the inputs dict is used.
            output_key: Optional key to read the assistant turn from; by
                default the first string value in the outputs dict is used.
        """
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
        """Format the chat memory into a string and return it."""
        with self._lock:
            history_str = ""
            for msg in self.chat_memory:
                role = msg.get("role", "")
                content = msg.get("content", "")
                history_str += f"{role}: {content}\n"

        return {self.memory_key: history_str.strip()}

    def save_context(self, inputs: dict[str, Any], outputs: dict[str, Any]) -> None:
        """Save the user input and the AI output to the chat history."""
        user_input = self._pick(inputs, self.input_key)
        ai_output = self._pick(outputs, self.output_key)

        with self._lock:
            if user_input:
                self.chat_memory.append({"role": "Human", "content": user_input})
            if ai_output:
                self.chat_memory.append({"role": "AI", "content": ai_output})

    def clear(self) -> None:
        """Clear the memory buffer."""
        with self._lock:
            self.chat_memory = []
