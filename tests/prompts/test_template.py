import pytest
from jinja2.exceptions import SecurityError

from promptpipe.core.exceptions import LLMFrameworkError
from promptpipe.prompts.template import PromptTemplate


def test_prompt_template_format():
    template = PromptTemplate("Hello {{ name }}, welcome to {{ place }}!")
    result = template.format(name="Alice", place="Wonderland")
    assert result == "Hello Alice, welcome to Wonderland!"


def test_prompt_template_invoke():
    template = PromptTemplate("Hello {{ name }}, welcome to {{ place }}!")
    result = template.invoke({"name": "Bob", "place": "the Matrix"})
    assert result == "Hello Bob, welcome to the Matrix!"


def test_missing_variable_fails_loud() -> None:
    """StrictUndefined: a missing variable must never render as empty string."""
    template = PromptTemplate("Hello {{ name }} from {{ city }}")

    with pytest.raises(LLMFrameworkError, match="city"):
        template.invoke({"name": "Ada"})


def test_variables_lists_referenced_names() -> None:
    template = PromptTemplate("Hello {{ name }} from {{ city }}")
    assert template.variables() == {"name", "city"}


def test_sandbox_blocks_unsafe_attribute_access() -> None:
    """Template strings are sandboxed — SSTI-style escapes raise, not execute."""
    template = PromptTemplate("{{ ''.__class__ }}")

    with pytest.raises(SecurityError):
        template.format()


def test_error_message_names_required_and_provided_variables() -> None:
    template = PromptTemplate("{{ a }} and {{ b }}")

    with pytest.raises(LLMFrameworkError) as excinfo:
        template.format(a=1)

    message = str(excinfo.value)
    assert "'b'" in message
    assert "a" in message
