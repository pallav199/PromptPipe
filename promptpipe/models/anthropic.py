import os
from typing import Any
from anthropic import Anthropic
from anthropic import APIError, APIConnectionError, RateLimitError
from promptpipe.core.language_model import BaseLanguageModel, LLMResult
from promptpipe.core.exceptions import ModelError

class AnthropicChatModel(BaseLanguageModel):
    """Wrapper for the Anthropic Claude API.
    
    Provides an integration with Anthropic's language models.
    """
    
    def __init__(
        self, 
        model_name: str = "claude-3-haiku-20240307", 
        api_key: str | None = None, 
        max_tokens: int = 1024
    ):
        """Initialize the Anthropic model wrapper.
        
        Args:
            model_name (str): The specific Claude model to use.
            api_key (str | None): API key for Anthropic. If None, it will look for ANTHROPIC_API_KEY env variable.
            max_tokens (int): The maximum number of tokens to generate in the response.
        """
        self.model_name = model_name
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.max_tokens = max_tokens
        
        if not self.api_key:
            raise ValueError("Anthropic API key must be provided or set in ANTHROPIC_API_KEY environment variable.")
            
        self.client = Anthropic(api_key=self.api_key)

    def generate(self, prompt: str, **kwargs: Any) -> LLMResult:
        """Generate a response from the Anthropic API."""
        try:
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=self.max_tokens,
                messages=[{"role": "user", "content": prompt}],
                **kwargs
            )
            
            content = response.content[0].text
            usage = {
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            }
            return LLMResult(content=content, usage=usage)
            
        except (APIError, APIConnectionError, RateLimitError) as e:
            raise ModelError(f"Error communicating with Anthropic API: {str(e)}") from e
