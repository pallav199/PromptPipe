from promptpipe.tools.base import tool
from typing import Any

@tool(
    name="calculator",
    description="Useful for when you need to answer questions about math."
)
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression.
    
    Warning: Uses eval() internally. In a real production system,
    use a safer math evaluation library.
    """
    try:
        # Very basic safety check, though eval is inherently unsafe.
        allowed_chars = set("0123456789+-*/(). ")
        if not all(c in allowed_chars for c in expression):
            return "Error: Invalid characters in expression."
            
        result = eval(expression, {"__builtins__": None}, {})
        return str(result)
    except Exception as e:
        return f"Error: {e}"
