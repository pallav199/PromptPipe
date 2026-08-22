from promptpipe.tools.base import tool, Tool
from promptpipe.tools.builtin.calculator import calculator

def test_tool_decorator():
    @tool("greet", "Greets a person")
    def greet(name: str) -> str:
        return f"Hello, {name}!"
        
    assert isinstance(greet, Tool)
    assert greet.name == "greet"
    
    # Test execution via invoke
    res = greet.invoke({"name": "Alice"})
    assert res == "Hello, Alice!"
    
def test_calculator_tool():
    res = calculator.invoke({"expression": "2 + 2 * 3"})
    assert res == "8"
    
    res_err = calculator.invoke({"expression": "2 + a"})
    assert "Error:" in res_err
