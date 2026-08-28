import ast
import operator
from typing import Any

from promptpipe.tools.base import tool

_MAX_EXPONENT = 10000


def _safe_pow(base: Any, exp: Any) -> Any:
    """Safely compute base ** exp with exponent magnitude guard.

    Guards against CPU starvation and memory exhaustion from computing huge powers
    (e.g., 9**99999999).
    """
    if abs(exp) > _MAX_EXPONENT:
        raise ValueError(f"exponent {exp!r} exceeds maximum limit of {_MAX_EXPONENT}")
    return operator.pow(base, exp)


# Supported binary operators, mapped to their safe implementations.
_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _safe_pow,
}

# Supported unary operators.
_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> Any:
    """Recursively evaluate a whitelisted AST subtree."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(
        f"unsupported element {type(node).__name__!r}; "
        "only arithmetic on numbers is allowed"
    )


def calculate(expression: str) -> str:
    """Safely evaluate an arithmetic expression and return the result as a string.

    Uses the `ast` module to whitelist exactly numbers, + - * / // % ** and
    unary +/-, so LLM-supplied input can never execute arbitrary code. Bad
    input never raises: it returns an "Error: ..." string so the agent loop
    can feed it back as an observation instead of crashing.
    """
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree)
        return str(result)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError) as e:
        return f"Error: cannot evaluate {expression!r} ({e})"


calculator = tool(
    name="calculator",
    description=(
        "Useful for answering math questions. Input should be a pure arithmetic "
        "expression, e.g. '10 * 5' or '(2 + 3) / 4'."
    ),
)(calculate)
