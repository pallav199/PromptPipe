import pytest
from pydantic import BaseModel

from promptpipe.core.exceptions import LLMFrameworkError
from promptpipe.core.language_model import LLMResult
from promptpipe.parsers.json_parser import JSONOutputParser
from promptpipe.parsers.pydantic_parser import PydanticOutputParser


class UserInfo(BaseModel):
    name: str
    age: int


def test_json_parser():
    parser = JSONOutputParser()

    # Test valid JSON
    result = LLMResult(content='{"key": "value"}')
    parsed = parser.invoke(result)
    assert parsed == {"key": "value"}

    # Test JSON inside markdown
    result_md = LLMResult(content='Here is your JSON:\n```json\n{"a": 1}\n```')
    parsed_md = parser.invoke(result_md)
    assert parsed_md == {"a": 1}

    # Test invalid JSON raises LLMFrameworkError
    with pytest.raises(LLMFrameworkError):
        parser.invoke(LLMResult(content="Not a JSON string"))


def test_json_parser_handles_prose_wrapped_json():
    """Models often wrap bare JSON in sentences — the balanced-scan fallback
    must find it."""
    parser = JSONOutputParser()

    assert parser.invoke(LLMResult(content='Sure! {"a": 1} hope that helps')) == {
        "a": 1
    }
    assert parser.invoke(
        LLMResult(content="The answer is [1, 2, 3] as requested.")
    ) == [1, 2, 3]


def test_json_parser_balanced_scan_respects_strings():
    """Braces inside JSON string literals must not confuse the scanner."""
    from promptpipe.parsers.json_parser import extract_json

    text = 'prefix {"code": "if (x) { return \\"}\\"; }", "ok": true} suffix'
    assert extract_json(text) == {"code": 'if (x) { return "}"; }', "ok": True}


def test_parsing_error_carries_raw_output():
    from promptpipe.core.exceptions import OutputParsingError

    parser = JSONOutputParser()
    raw = "definitely not json"

    with pytest.raises(OutputParsingError) as excinfo:
        parser.parse(LLMResult(content=raw))

    assert excinfo.value.raw_output == raw


def test_pydantic_parser():
    parser = PydanticOutputParser(UserInfo)

    # Test valid parsing
    result = LLMResult(content='{"name": "Alice", "age": 30}')
    parsed = parser.invoke(result)
    assert isinstance(parsed, UserInfo)
    assert parsed.name == "Alice"
    assert parsed.age == 30

    # Test format instructions
    instructions = parser.get_format_instructions()
    assert "name" in instructions
    assert "age" in instructions

    # Test invalid schema
    with pytest.raises(LLMFrameworkError):
        parser.invoke(LLMResult(content='{"name": "Bob", "wrong_key": 25}'))
