import re
from collections.abc import Iterator
from typing import Any

from promptpipe.core.language_model import BaseLanguageModel, LLMResult


class FakeLLM(BaseLanguageModel):
    """A fake language model for testing purposes.

    This model returns a deterministic response without making any real API calls,
    ensuring that unit tests run quickly and cost nothing.

    Pass a list to script different responses per call (popped in order,
    cycling back to the start when exhausted) — e.g. first call emits a
    ReAct ``Action:``, second call the ``Final Answer:``.
    """

    model_name = "FakeLLM"

    def __init__(self, response: str | list[str] = "This is a fake response."):
        """Initialize the FakeLLM with one or more predetermined responses."""
        self.responses = [response] if isinstance(response, str) else list(response)
        if not self.responses:
            raise ValueError("FakeLLM needs at least one response")
        self.calls = 0
        self.prompts: list[str] = []

    def _next_response(self) -> str:
        response = self.responses[self.calls % len(self.responses)]
        self.calls += 1
        return response

    def generate(self, prompt: str, **kwargs: Any) -> LLMResult:
        """Return the scripted response and mock usage statistics."""
        self.prompts.append(prompt)
        response = self._next_response()
        return LLMResult(
            content=response,
            model=self.model_name,
            usage={
                "prompt_tokens": len(prompt.split()),
                "completion_tokens": len(response.split()),
                "total_tokens": len(prompt.split()) + len(response.split()),
            },
        )

    def stream(self, input_data: str, **kwargs: Any) -> Iterator[str]:
        """Yield the scripted response one word at a time."""
        response = self._next_response()
        for match in re.finditer(r"\S+\s*", response):
            yield match.group(0)
