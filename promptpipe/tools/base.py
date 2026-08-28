import asyncio
import inspect
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, create_model


class Tool(BaseModel):
    """A tool that an agent can call.

    Tools have a name, a description (so the LLM knows when to use it),
    an input schema (so the LLM knows what arguments to pass), and
    underlying sync (`func`) and/or async (`afunc`) execution handlers.
    """

    name: str
    description: str
    args_schema: type[BaseModel]
    func: Callable[..., Any] | None = None
    afunc: Callable[..., Any] | None = None

    def invoke(self, kwargs: dict[str, Any]) -> Any:
        """Execute the tool synchronously with the provided arguments.

        Validates the arguments against the schema before execution.
        Raises NotImplementedError if no synchronous implementation is available.
        """
        if self.func is None:
            raise NotImplementedError(
                f"Tool '{self.name}' does not implement synchronous invoke(). Use ainvoke() instead."
            )
        validated_args = self.args_schema(**kwargs)
        return self.func(**validated_args.model_dump())

    async def ainvoke(self, kwargs: dict[str, Any]) -> Any:
        """Execute the tool asynchronously with the provided arguments.

        Validates the arguments against the schema before execution.
        If an async implementation (`afunc`) is provided, it is awaited directly
        on the active event loop. Otherwise, the synchronous `func` is offloaded
        to a worker thread via `asyncio.to_thread` to prevent blocking.
        """
        validated_args = self.args_schema(**kwargs)
        dumped_args = validated_args.model_dump()
        if self.afunc is not None:
            return await self.afunc(**dumped_args)
        if self.func is not None:
            return await asyncio.to_thread(self.func, **dumped_args)
        raise NotImplementedError(
            f"Tool '{self.name}' does not implement func or afunc."
        )


def tool(name: str, description: str | None = None):
    """Decorator to easily create a Tool from a Python function.

    Accepts both synchronous functions and `async def` coroutine functions.
    It infers the args_schema from the function's type hints.
    """

    def decorator(func: Callable[..., Any]) -> Tool:
        sig = inspect.signature(func)
        fields = {}

        for param_name, param in sig.parameters.items():
            if param_name == "self" or param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue

            annotation = (
                param.annotation if param.annotation != inspect.Parameter.empty else Any
            )
            default = param.default if param.default != inspect.Parameter.empty else ...
            fields[param_name] = (annotation, default)

        # Create a dynamic Pydantic model for the function arguments
        model_name = (
            "".join(part.title() for part in name.replace("-", "_").split("_")) + "Args"
        )
        args_schema = create_model(model_name, **fields)  # type: ignore

        desc = description if description is not None else (inspect.getdoc(func) or "")

        if inspect.iscoroutinefunction(func):
            return Tool(
                name=name,
                description=desc,
                args_schema=args_schema,
                func=None,
                afunc=func,
            )

        return Tool(
            name=name,
            description=desc,
            args_schema=args_schema,
            func=func,
            afunc=None,
        )

    return decorator
