import pytest
from pydantic import BaseModel
from promptpipe.parsers.json_parser import JSONOutputParser
from promptpipe.parsers.pydantic_parser import PydanticOutputParser
from promptpipe.core.language_model import LLMResult
from promptpipe.core.exceptions import LLMFrameworkError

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
