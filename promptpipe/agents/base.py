from typing import Any

from promptpipe.core.runnable import Runnable


class BaseAgent(Runnable[dict[str, Any], dict[str, Any]]):
    """Base interface for all agents."""
