import inspect
from typing import Any, Callable, Type
from pydantic import BaseModel, Field, create_model

class Tool(BaseModel):
    """A tool that an agent can call.
    
    Tools have a name, a description (so the LLM knows when to use it),
    and an input schema (so the LLM knows what arguments to pass).
    """
    name: str
    description: str
    args_schema: Type[BaseModel]
    func: Callable[..., Any]
    
    def invoke(self, kwargs: dict[str, Any]) -> Any:
        """Execute the tool with the provided arguments.
        
        Validates the arguments against the schema before execution.
        """
        validated_args = self.args_schema(**kwargs)
        return self.func(**validated_args.model_dump())

def tool(name: str, description: str):
    """Decorator to easily create a Tool from a Python function.
    
    It infers the args_schema from the function's type hints.
    """
    def decorator(func: Callable[..., Any]) -> Tool:
        sig = inspect.signature(func)
        fields = {}
        
        for param_name, param in sig.parameters.items():
            if param_name == "self":
                continue
            
            annotation = param.annotation if param.annotation != inspect.Parameter.empty else Any
            default = param.default if param.default != inspect.Parameter.empty else ...
            fields[param_name] = (annotation, default)
            
        # Create a dynamic Pydantic model for the function arguments
        args_schema = create_model(f"{name.title()}Args", **fields) # type: ignore
        
        return Tool(
            name=name,
            description=description,
            args_schema=args_schema,
            func=func
        )
    return decorator
