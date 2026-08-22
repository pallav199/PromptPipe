import os
from typing import Any
from openai import OpenAI
from openai import APIError, APIConnectionError, RateLimitError
from promptpipe.core.language_model import BaseLanguageModel, LLMResult
from promptpipe.core.exceptions import ModelError

class OpenAIChatModel(BaseLanguageModel):
    """Wrapper for the OpenAI Chat API.
    
    Provides an integration with OpenAI's language models.
    """
    
    def __init__(
        self, 
        model_name: str = "gpt-3.5-turbo", 
        api_key: str | None = None
    ):
        """Initialize the OpenAI model wrapper.
        
        Args:
            model_name (str): The specific OpenAI model to use.
            api_key (str | None): API key for OpenAI. If None, it will look for OPENAI_API_KEY env variable.
        """
        self.model_name = model_name
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        
        if not self.api_key:
            raise ValueError("OpenAI API key must be provided or set in OPENAI_API_KEY environment variable.")
            
        self.client = OpenAI(api_key=self.api_key)

    def generate(self, prompt: str, **kwargs: Any) -> LLMResult:
        """Generate a response from the OpenAI API."""
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                **kwargs
            )
            
            content = response.choices[0].message.content or ""
            usage = {}
            if response.usage:
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }
            return LLMResult(content=content, usage=usage)
            
        except (APIError, APIConnectionError, RateLimitError) as e:
            raise ModelError(f"Error communicating with OpenAI API: {str(e)}") from e
