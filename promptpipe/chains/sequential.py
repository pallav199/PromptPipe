from typing import Any
from promptpipe.core.runnable import Runnable
from promptpipe.memory.base import BaseMemory

class Chain(Runnable[dict[str, Any], dict[str, Any]]):
    """A Chain is a Runnable wrapper that also injects Memory before executing
    the underlying Runnable, and saves the output to Memory afterwards.
    """
    
    def __init__(self, runnable: Runnable[Any, Any], memory: BaseMemory | None = None, output_key: str = "output"):
        """Initialize the chain.
        
        Args:
            runnable: The underlying runnable sequence (e.g. PromptTemplate | LLM | Parser)
            memory: Optional memory instance to manage conversation state.
            output_key: The key used to wrap the final output in a dict if it isn't one.
        """
        self.runnable = runnable
        self.memory = memory
        self.output_key = output_key
        
    def invoke(self, input_data: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        """Execute the chain with memory injection."""
        chain_inputs = input_data.copy()
        
        # 1. Load memory variables
        if self.memory:
            memory_vars = self.memory.load_memory_variables(chain_inputs)
            chain_inputs.update(memory_vars)
            
        # 2. Execute runnable
        output = self.runnable.invoke(chain_inputs, **kwargs)
        
        # 3. Format output as dict if necessary
        if not isinstance(output, dict):
            output_dict = {self.output_key: output}
        else:
            output_dict = output
            
        # 4. Save to memory
        if self.memory:
            self.memory.save_context(input_data, output_dict)
            
        return output_dict
