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


# Alias for interface compatibility with PascalCase naming
JsonOutputParser = JSONOutputParser


def extract_json(text: str) -> Any:
    """Pull the first JSON value out of raw LLM text and decode it.

    Shared with parsers that build on JSON extraction (e.g. Pydantic
    validation) but need their own typed parse() contract.

    Raises:
        OutputParsingError: If no decodable JSON value is present.
    """
    original = text
    cleaned = text.strip()

    # Prefer an explicitly fenced block when markdown formatting is present.
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
    if match:
        fenced_candidate = match.group(1).strip()
        try:
            return json.loads(fenced_candidate)
        except json.JSONDecodeError:
            pass

    # Try full text directly (bare JSON object, array, or primitive)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Fall back to scanning for balanced regions — handles prose-wrapped or
    # trailing-commented JSON that models emit in practice.
    for candidate in _balanced_regions(cleaned):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    raise OutputParsingError(
        f"Failed to parse JSON from LLM output: {cleaned[:200]}", raw_output=original
    )


_BRACKET_PAIRS: dict[str, str] = {"{": "}", "[": "]"}


def _balanced_regions(text: str) -> Iterator[str]:
    """Yield string-aware balanced {...} and [...] substrings, outermost first."""
    for index, char in enumerate(text):
        if char not in _BRACKET_PAIRS:
            continue
        end = _matching_index(text, index)
        if end != -1:
            yield text[index : end + 1]


def _matching_index(text: str, open_index: int) -> int:
    """Index of the bracket closing text[open_index], honoring string literals."""
    if (
        open_index < 0
        or open_index >= len(text)
        or text[open_index] not in _BRACKET_PAIRS
    ):
        return -1

    stack: list[str] = []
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
        elif char in _BRACKET_PAIRS:
            stack.append(char)
        elif char in ("}", "]"):
            if not stack or _BRACKET_PAIRS[stack.pop()] != char:
                return -1
            if not stack:
                return i
    return -1
