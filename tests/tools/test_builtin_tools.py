import pytest
from pydantic import ValidationError

from promptpipe.tools.builtin.calculator import calculator
from promptpipe.tools.builtin.web_search import web_search_tool


class TestCalculator:
    def test_basic_arithmetic(self):
        assert calculator.invoke({"expression": "10 * 5"}) == "50"

    def test_operator_precedence(self):
        assert calculator.invoke({"expression": "2 + 3 * 4"}) == "14"

    def test_parentheses_and_floats(self):
        assert calculator.invoke({"expression": "(2 + 3) / 4"}) == "1.25"

    def test_unary_minus_and_power(self):
        assert calculator.invoke({"expression": "-2 ** 3"}) == "-8"

    def test_division_by_zero_returns_error(self):
        result = calculator.invoke({"expression": "1 / 0"})
        assert result.startswith("Error:")

    def test_attribute_access_is_never_executed(self):
        # Attempting to reach dunder attributes must fail safely, not run.
        result = calculator.invoke({"expression": "().__class__.__bases__"})
        assert result.startswith("Error:")
        # No evaluated object leaked back — just the echoed input + reason.
        assert result.endswith("only arithmetic on numbers is allowed)")

    def test_names_are_never_executed(self):
        result = calculator.invoke({"expression": "__import__('os').system('ls')"})
        assert result.startswith("Error:")

    def test_syntax_error_returns_error(self):
        result = calculator.invoke({"expression": "10 *"})
        assert result.startswith("Error:")

    def test_schema_is_inferred(self):
        assert "expression" in calculator.args_schema.model_json_schema()["properties"]

    def test_invalid_args_rejected(self):
        with pytest.raises(ValidationError):
            calculator.invoke({"wrong_arg": "1 + 1"})


class TestWebSearchStub:
    def test_returns_canned_result_containing_query(self):
        result = web_search_tool.invoke({"query": "capital of France"})
        assert "capital of France" in result

    def test_has_name_and_description(self):
        assert web_search_tool.name == "web_search"
        assert web_search_tool.description
