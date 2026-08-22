import json
import re
from typing import Any
from promptpipe.parsers.base import BaseOutputParser
from promptpipe.core.language_model import LLMResult
from promptpipe.core.exceptions import LLMFrameworkError

class JSONOutputParser(BaseOutputParser[dict[str, Any] | list[Any]]):
    """Parses LLM output string into a JSON object (dict or list).
    
    It uses a regex to find the first JSON block (either {} or []) in the text.
    """
    
    def parse(self, result: LLMResult) -> dict[str, Any] | list[Any]:
        """Extract and parse the JSON string from the result content."""
        text = result.content.strip()
        
        # Try to find a JSON block using regex if there's markdown formatting
        match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
        if match:
            text = match.group(1).strip()
            
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMFrameworkError(f"Failed to parse JSON from LLM output: {text}") from e
