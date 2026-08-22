from abc import ABC, abstractmethod
from typing import Any, TypeVar, Generic
from promptpipe.core.runnable import Runnable
from promptpipe.core.language_model import LLMResult

T = TypeVar('T')

class BaseOutputParser(Runnable[LLMResult, T], ABC):
    """Base class for all output parsers.
    
    Parsers take the raw LLMResult and convert it into a structured format (e.g., dict, Pydantic model).
    """
    
    @abstractmethod
    def parse(self, result: LLMResult) -> T:
        """Parse the raw result into the desired output type."""
        pass
        
    def invoke(self, input_data: LLMResult, **kwargs: Any) -> T:
        """Execute the parser on the given LLMResult."""
        return self.parse(input_data)
