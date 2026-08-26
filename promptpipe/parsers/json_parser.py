import json
import re
from collections.abc import Iterator
from typing import Any

from promptpipe.core.exceptions import OutputParsingError
from promptpipe.core.language_model import LLMResult
from promptpipe.parsers.base import BaseOutputParser


class JSONOutputParser(BaseOutputParser[dict[str, Any] | list[Any]]):
    """Parses LLM output string into a JSON object (dict or list).

    Extraction strategy, most to least common: a fenced ```json block, the
    whole text as bare JSON, then — for models that wrap JSON in prose like
    ``Sure! {"a": 1} hope that helps`` — the first balanced brace/bracket
    region anywhere in the text.
    """

    def parse(self, result: LLMResult) -> dict[str, Any] | list[Any]:
        """Extract and parse the JSON string from the result content."""
        return extract_json(result.content)


def extract_json(text: str) -> Any:
    """Pull the first JSON value out of raw LLM text and decode it.

    Shared with parsers that build on JSON extraction (e.g. Pydantic
    validation) but need their own typed parse() contract.

    Raises:
        OutputParsingError: If no decodable JSON value is present.
    """
    original = text
    text = text.strip()

    # Prefer an explicitly fenced block when markdown formatting is present.
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        text = match.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fall back to scanning for balanced regions — handles prose-wrapped or
    # trailing-commented JSON that models emit in practice.
    for candidate in _balanced_regions(text):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    raise OutputParsingError(
        f"Failed to parse JSON from LLM output: {text[:200]}", raw_output=original
    )


def _balanced_regions(text: str) -> Iterator[str]:
    """Yield string-aware balanced {...} and [...] substrings, outermost first."""
    for index, char in enumerate(text):
        if char not in "{[":
            continue
        end = _matching_index(text, index)
        if end != -1:
            yield text[index : end + 1]


def _matching_index(text: str, open_index: int) -> int:
    """Index of the bracket closing text[open_index], honoring string literals."""
    closer = "}" if text[open_index] == "{" else "]"
    depth = 0
    in_string = False
    escaped = False
    for i in range(open_index, len(text)):
        char = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "{[":
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return i
    return -1
