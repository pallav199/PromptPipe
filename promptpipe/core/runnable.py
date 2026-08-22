from typing import Any, TypeVar, Protocol, Generic
from abc import abstractmethod

InputType = TypeVar("InputType", contravariant=True)
OutputType = TypeVar("OutputType", covariant=True)

class Runnable(Protocol[InputType, OutputType]):
    """The universal composable unit of the framework.
    
    Every core class (LLM, PromptTemplate, OutputParser, Chain) implements Runnable.
    This interface ensures that components can be seamlessly chained together using
    the pipe operator (|), similar to Unix pipelines.
    """
    
    @abstractmethod
    def invoke(self, input_data: InputType, **kwargs: Any) -> OutputType:
        """Execute the runnable on the provided input data."""
        ...

    def __or__(self, other: "Runnable[OutputType, Any]") -> "Runnable[InputType, Any]":
        """Overload the pipe operator (|) to compose runnables into a sequence."""
        return RunnableSequence(self, other)

class RunnableSequence(Runnable[InputType, OutputType]):
    """A sequence of Runnables executed in order.
    
    The output of the first runnable is passed as the input to the second runnable.
    This class is typically instantiated via the `|` operator on Runnables.
    """
    
    def __init__(self, first: Runnable[InputType, Any], second: Runnable[Any, OutputType]):
        self.first = first
        self.second = second

    def invoke(self, input_data: InputType, **kwargs: Any) -> OutputType:
        """Execute the first runnable, then pass its output to the second runnable."""
        intermediate = self.first.invoke(input_data, **kwargs)
        # Note: In a complete implementation, kwargs might need to be split or routed 
        # depending on the runnables. For now, we pass them down the chain.
        return self.second.invoke(intermediate, **kwargs)
