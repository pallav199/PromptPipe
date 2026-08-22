from typing import Any
from promptpipe.core.language_model import BaseLanguageModel, LLMResult

class FakeLLM(BaseLanguageModel):
    """A fake language model for testing purposes.
    
    This model returns a deterministic response without making any real API calls,
    ensuring that unit tests run quickly and cost nothing.
    """
    
    def __init__(self, response: str = "This is a fake response."):
        """Initialize the FakeLLM with a predetermined response."""
        self.response = response

    def generate(self, prompt: str, **kwargs: Any) -> LLMResult:
        """Return the predetermined response and mock usage statistics."""
        # We can optionally inspect 'prompt' or 'kwargs' if we want to mock specific behavior
        return LLMResult(
            content=self.response,
            usage={
                "prompt_tokens": len(prompt.split()),
                "completion_tokens": len(self.response.split()),
                "total_tokens": len(prompt.split()) + len(self.response.split())
            }
        )
