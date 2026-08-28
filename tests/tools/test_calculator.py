import pytest
from pydantic import ValidationError

from promptpipe.tools.builtin.calculator import (
    _MAX_EXPONENT,
    _safe_pow,
    calculate,
    calculator,
)


class TestCalculatorArithmetic:
    """Test standard arithmetic evaluation across all supported operators."""

    def test_basic_addition(self):
        assert calculate("10 + 5") == "15"

    def test_basic_subtraction(self):
        assert calculate("10 - 4") == "6"

    def test_basic_multiplication(self):
        assert calculate("6 * 7") == "42"

    def test_basic_division(self):
        assert calculate("15 / 3") == "5.0"

    def test_floor_division(self):
        assert calculate("17 // 3") == "5"

    def test_modulo(self):
        assert calculate("17 % 5") == "2"

    def test_power(self):
        assert calculate("2 ** 8") == "256"

    def test_unary_operators(self):
        assert calculate("-5 + +3") == "-2"
        assert calculate("-(-4)") == "4"

    def test_operator_precedence(self):
        assert calculate("2 + 3 * 4") == "14"
        assert calculate("(2 + 3) * 4") == "20"

    def test_nested_parentheses(self):
        assert calculate("((2 + 3) * (4 - 1)) / 5") == "3.0"

    def test_negative_power(self):
        assert calculate("2 ** -2") == "0.25"

    def test_floating_point_arithmetic(self):
        assert calculate("1.5 * 4.0") == "6.0"


class TestCalculatorOverflowGuards:
    """Test security boundaries protecting against CPU starvation and overflow."""

    def test_safe_pow_direct(self):
        assert _safe_pow(2, 10) == 1024
        with pytest.raises(ValueError, match="exceeds maximum limit"):
            _safe_pow(9, 10001)

    def test_large_power_attack_prevented(self):
        # 9**99999999 must not freeze CPU or crash, but return an error string
        result = calculate("9 ** 99999999")
        assert result.startswith("Error:")
        assert f"exceeds maximum limit of {_MAX_EXPONENT}" in result

    def test_exponent_limit_boundary(self):
        # Within limit
        assert calculate("1 ** 10000") == "1"
        # Over limit
        result = calculate(f"1 ** {_MAX_EXPONENT + 1}")
        assert result.startswith("Error:")
        assert "exceeds maximum limit" in result

    def test_negative_exponent_limit(self):
        result = calculate(f"2 ** -{_MAX_EXPONENT + 1}")
        assert result.startswith("Error:")
        assert "exceeds maximum limit" in result

    def test_floating_point_overflow(self):
        # Float overflow (e.g. 10.0 ** 1000 or 1e200 * 1e200) produces OverflowError
        result = calculate("10.0 ** 1000")
        assert result.startswith("Error:")
        assert "Result too large" in result or "overflow" in result.lower()

    def test_large_integer_to_string_conversion_limit(self):
        # Python 3.11+ limits int-to-str conversion to 4300 digits
        result = calculate("10 ** 5000")
        assert result.startswith("Error:")
        assert "Exceeds the limit" in result or "digits" in result


class TestCalculatorErrorHandling:
    """Test AST sandboxing and error propagation."""

    def test_division_by_zero(self):
        result = calculate("10 / 0")
        assert result.startswith("Error:")
        assert "division by zero" in result

    def test_syntax_error(self):
        result = calculate("10 + * 2")
        assert result.startswith("Error:")

    def test_empty_expression(self):
        result = calculate("")
        assert result.startswith("Error:")

    def test_disallowed_function_call(self):
        result = calculate("abs(-5)")
        assert result.startswith("Error:")
        assert "only arithmetic on numbers is allowed" in result

    def test_disallowed_attribute_access(self):
        result = calculate("().__class__.__bases__")
        assert result.startswith("Error:")
        assert "only arithmetic on numbers is allowed" in result

    def test_disallowed_names(self):
        result = calculate("__import__('os').system('ls')")
        assert result.startswith("Error:")
        assert "only arithmetic on numbers is allowed" in result

    def test_disallowed_literals(self):
        assert calculate("'hello' + 'world'").startswith("Error:")
        assert calculate("[1, 2, 3]").startswith("Error:")
        assert calculate("{'a': 1}").startswith("Error:")

    def test_disallowed_bitwise_and_boolean_ops(self):
        assert calculate("True and False").startswith("Error:")
        assert calculate("5 & 3").startswith("Error:")


class TestCalculatorToolIntegration:
    """Test the exported Tool instance."""

    def test_tool_attributes(self):
        assert calculator.name == "calculator"
        assert "math" in calculator.description.lower()
        assert "expression" in calculator.args_schema.model_json_schema()["properties"]

    def test_tool_invoke_valid(self):
        assert calculator.invoke({"expression": "21 * 2"}) == "42"

    def test_tool_invoke_error(self):
        result = calculator.invoke({"expression": "bad input"})
        assert result.startswith("Error:")

    def test_tool_invoke_validation_failure(self):
        with pytest.raises(ValidationError):
            calculator.invoke({"wrong_key": "1 + 1"})
