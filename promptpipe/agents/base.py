from abc import ABC, abstractmethod
from typing import Any
from promptpipe.core.runnable import Runnable

class BaseAgent(Runnable[dict[str, Any], dict[str, Any]], ABC):
    """Abstract interface for all agents."""
    pass
