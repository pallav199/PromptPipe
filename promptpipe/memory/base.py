from abc import ABC, abstractmethod
from typing import Any

class BaseMemory(ABC):
    """Abstract interface for conversation state and memory."""
    
    @abstractmethod
    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Return memory state to inject into the prompt."""
        pass
        
    @abstractmethod
    def save_context(self, inputs: dict[str, Any], outputs: dict[str, Any]) -> None:
        """Save the context of this execution run to memory."""
        pass
        
    @abstractmethod
    def clear(self) -> None:
        """Clear memory contents."""
        pass
