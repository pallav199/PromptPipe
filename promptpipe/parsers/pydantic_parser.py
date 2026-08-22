from typing import Any, TypeVar, Generic, Type
from pydantic import BaseModel, ValidationError
from promptpipe.parsers.json_parser import JSONOutputParser
from promptpipe.core.language_model import LLMResult
from promptpipe.core.exceptions import LLMFrameworkError

T = TypeVar('T', bound=BaseModel)

class PydanticOutputParser(JSONOutputParser, Generic[T]):
    """Parses LLM output into a specific Pydantic model.
    
    Inherits from JSONOutputParser to extract the JSON first, 
    then validates it against the provided Pydantic schema.
    """
    
    def __init__(self, pydantic_object: Type[T]):
        """Initialize with the target Pydantic model class.
        
        Args:
            pydantic_object: The Pydantic model class to parse into.
        """
        self.pydantic_object = pydantic_object
        
    def parse(self, result: LLMResult) -> T:
        """Parse JSON and validate it into the Pydantic model."""
        json_obj = super().parse(result)
        
        try:
            return self.pydantic_object.model_validate(json_obj)
        except ValidationError as e:
            raise LLMFrameworkError(f"Failed to validate output against Pydantic model: {e}") from e
            
    def get_format_instructions(self) -> str:
        """Return instructions on how the LLM should format its output based on the schema."""
        schema = self.pydantic_object.model_json_schema()
        return (
            "Please output a valid JSON object matching the following schema:\n"
            f"```json\n{schema}\n```"
        )
