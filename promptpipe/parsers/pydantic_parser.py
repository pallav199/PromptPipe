from typing import Generic, TypeVar

from pydantic import BaseModel, ValidationError

from promptpipe.core.exceptions import OutputParsingError
from promptpipe.core.language_model import LLMResult
from promptpipe.parsers.base import BaseOutputParser
from promptpipe.parsers.json_parser import extract_json

T = TypeVar("T", bound=BaseModel)


class PydanticOutputParser(BaseOutputParser[T], Generic[T]):
    """Parses LLM output into a specific Pydantic model.

    Reuses the shared JSON extraction from JSONOutputParser, then validates
    the decoded object against the provided Pydantic schema.
    """

    def __init__(self, pydantic_object: type[T]):
        """Initialize with the target Pydantic model class.

        Args:
            pydantic_object: The Pydantic model class to parse into.
        """
        self.pydantic_object = pydantic_object

    def parse(self, result: LLMResult) -> T:
        """Parse JSON and validate it into the Pydantic model."""
        json_obj = extract_json(result.content)

        try:
            return self.pydantic_object.model_validate(json_obj)
        except ValidationError as e:
            raise OutputParsingError(
                f"Failed to validate output against Pydantic model: {e}",
                raw_output=result.content,
            ) from e

    def get_format_instructions(self) -> str:
        """Return instructions on how the LLM should format its output based on the schema."""
        schema = self.pydantic_object.model_json_schema()
        return (
            "Please output a valid JSON object matching the following schema:\n"
            f"```json\n{schema}\n```"
        )
