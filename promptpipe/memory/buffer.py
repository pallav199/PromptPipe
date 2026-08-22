from typing import Any
from promptpipe.memory.base import BaseMemory

class ConversationBufferMemory(BaseMemory):
    """A simple memory buffer that keeps the entire conversation history."""
    
    def __init__(self, memory_key: str = "history"):
        """Initialize the memory buffer.
        
        Args:
            memory_key (str): The key under which the history will be injected into the prompt.
        """
        self.memory_key = memory_key
        self.chat_memory: list[dict[str, str]] = []
        
    def load_memory_variables(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Format the chat memory into a string and return it."""
        history_str = ""
        for msg in self.chat_memory:
            role = msg.get("role", "")
            content = msg.get("content", "")
            history_str += f"{role}: {content}\n"
            
        return {self.memory_key: history_str.strip()}
        
    def save_context(self, inputs: dict[str, Any], outputs: dict[str, Any]) -> None:
        """Save the user input and the AI output to the chat history."""
        # This assumes a single primary input string and a single primary output string.
        # For simplicity, we just grab the first string value we find, 
        # or rely on specific keys if provided.
        
        # We assume the user input is the most salient string value in inputs
        user_input = next((v for v in inputs.values() if isinstance(v, str)), "")
        
        # We assume the output is the raw text (which is typical for basic chains)
        ai_output = next((v for v in outputs.values() if isinstance(v, str)), "")
        
        if user_input:
            self.chat_memory.append({"role": "Human", "content": user_input})
        if ai_output:
            self.chat_memory.append({"role": "AI", "content": ai_output})
            
    def clear(self) -> None:
        """Clear the memory buffer."""
        self.chat_memory = []
