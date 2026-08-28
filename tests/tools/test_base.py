import asyncio
import threading
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from promptpipe.tools.base import Tool, tool


class DummyArgs(BaseModel):
    x: int
    y: int = 10


class TestToolDirectInstantiation:
    """Test direct instantiation of the Tool class."""

    def test_sync_tool_invoke(self):
        def add(x: int, y: int) -> int:
            return x + y

        t = Tool(
            name="add", description="adds x and y", args_schema=DummyArgs, func=add
        )
        assert t.invoke({"x": 5, "y": 15}) == 20
        assert t.invoke({"x": 5}) == 15

    @pytest.mark.asyncio
    async def test_sync_tool_ainvoke(self):
        def multiply(x: int, y: int) -> int:
            return x * y

        t = Tool(
            name="mult", description="multiplies", args_schema=DummyArgs, func=multiply
        )
        result = await t.ainvoke({"x": 3, "y": 4})
        assert result == 12

    @pytest.mark.asyncio
    async def test_async_tool_ainvoke(self):
        async def async_add(x: int, y: int) -> int:
            await asyncio.sleep(0.001)
            return x + y

        t = Tool(
            name="async_add",
            description="async add",
            args_schema=DummyArgs,
            afunc=async_add,
        )
        result = await t.ainvoke({"x": 10, "y": 20})
        assert result == 30

    def test_async_tool_invoke_raises_not_implemented(self):
        async def async_fn(x: int, y: int) -> int:
            return x + y

        t = Tool(
            name="async_tool",
            description="async only",
            args_schema=DummyArgs,
            afunc=async_fn,
        )
        with pytest.raises(
            NotImplementedError, match="does not implement synchronous invoke"
        ):
            t.invoke({"x": 1, "y": 2})

    @pytest.mark.asyncio
    async def test_dual_tool_prefers_afunc_in_ainvoke(self):
        def sync_version(x: int, y: int) -> str:
            return f"sync: {x + y}"

        async def async_version(x: int, y: int) -> str:
            return f"async: {x + y}"

        t = Tool(
            name="dual",
            description="dual implementation",
            args_schema=DummyArgs,
            func=sync_version,
            afunc=async_version,
        )
        assert t.invoke({"x": 1, "y": 2}) == "sync: 3"
        assert await t.ainvoke({"x": 1, "y": 2}) == "async: 3"

    @pytest.mark.asyncio
    async def test_empty_tool_raises_not_implemented(self):
        t = Tool(
            name="empty",
            description="empty",
            args_schema=DummyArgs,
            func=None,
            afunc=None,
        )
        with pytest.raises(NotImplementedError):
            t.invoke({"x": 1})
        with pytest.raises(NotImplementedError):
            await t.ainvoke({"x": 1})

    def test_tool_validation_error_invoke(self):
        def identity(x: int, y: int) -> int:
            return x

        t = Tool(name="id", description="id", args_schema=DummyArgs, func=identity)
        with pytest.raises(ValidationError):
            t.invoke({"invalid_key": 123})

    @pytest.mark.asyncio
    async def test_tool_validation_error_ainvoke(self):
        async def async_id(x: int, y: int) -> int:
            return x

        t = Tool(
            name="async_id", description="id", args_schema=DummyArgs, afunc=async_id
        )
        with pytest.raises(ValidationError):
            await t.ainvoke({"x": "not_an_int"})

    def test_tool_exception_propagation_sync_invoke(self):
        def failing_func(x: int, y: int) -> int:
            raise ValueError("custom sync error")

        t = Tool(
            name="fail", description="fails", args_schema=DummyArgs, func=failing_func
        )
        with pytest.raises(ValueError, match="custom sync error"):
            t.invoke({"x": 1})

    @pytest.mark.asyncio
    async def test_tool_exception_propagation_sync_ainvoke(self):
        def failing_func(x: int, y: int) -> int:
            raise RuntimeError("custom thread error")

        t = Tool(
            name="fail", description="fails", args_schema=DummyArgs, func=failing_func
        )
        with pytest.raises(RuntimeError, match="custom thread error"):
            await t.ainvoke({"x": 1})

    @pytest.mark.asyncio
    async def test_tool_exception_propagation_async_ainvoke(self):
        async def async_failing_func(x: int, y: int) -> int:
            raise ZeroDivisionError("custom async error")

        t = Tool(
            name="fail",
            description="fails",
            args_schema=DummyArgs,
            afunc=async_failing_func,
        )
        with pytest.raises(ZeroDivisionError, match="custom async error"):
            await t.ainvoke({"x": 1})


class TestToolDecoratorSync:
    """Test @tool decorator on synchronous functions."""

    def test_sync_tool_decorator_attributes(self):
        @tool("greet", "Greets a person")
        def greet(name: str) -> str:
            return f"Hello, {name}!"

        assert isinstance(greet, Tool)
        assert greet.name == "greet"
        assert greet.description == "Greets a person"
        assert greet.func is not None
        assert greet.afunc is None

    @pytest.mark.asyncio
    async def test_sync_tool_decorator_invoke_and_ainvoke(self):
        @tool("add_numbers", "Add two numbers")
        def add(a: int, b: int) -> int:
            return a + b

        assert add.invoke({"a": 10, "b": 20}) == 30
        assert await add.ainvoke({"a": 10, "b": 20}) == 30

    def test_sync_tool_decorator_with_defaults(self):
        @tool("power", "Calculates base ** exp")
        def power(base: int, exp: int = 2) -> int:
            return base**exp

        assert power.invoke({"base": 3}) == 9
        assert power.invoke({"base": 3, "exp": 3}) == 27

    def test_sync_tool_decorator_unannotated_args(self):
        @tool("echo", "Echoes input")
        def echo(val):
            return str(val)

        assert echo.invoke({"val": 123}) == "123"
        assert echo.invoke({"val": "test"}) == "test"

    def test_sync_tool_decorator_schema_properties(self):
        @tool("user_info", "Formats user info")
        def format_user(username: str, age: int, is_active: bool = True) -> str:
            return f"{username}:{age}:{is_active}"

        schema = format_user.args_schema.model_json_schema()
        assert "username" in schema["properties"]
        assert "age" in schema["properties"]
        assert "is_active" in schema["properties"]
        assert "username" in schema.get("required", [])
        assert "age" in schema.get("required", [])
        assert "is_active" not in schema.get("required", [])

    def test_sync_tool_decorator_docstring_fallback(self):
        @tool(name="docstring_tool")
        def my_tool(x: int) -> int:
            """This is the docstring description."""
            return x * 2

        assert my_tool.description == "This is the docstring description."

    def test_sync_tool_decorator_skips_self(self):
        class Service:
            @tool("service_method", "Calls method")
            def do_work(self, task_id: str) -> str:
                return f"done: {task_id}"

        svc = Service()
        tool_instance = svc.do_work
        schema = tool_instance.args_schema.model_json_schema()
        assert "self" not in schema["properties"]
        assert "task_id" in schema["properties"]

    def test_sync_tool_decorator_skips_varargs_and_kwargs(self):
        @tool("flexible", "Handles extra args")
        def flexible(x: int, *args: Any, **kwargs: Any) -> int:
            return x

        schema = flexible.args_schema.model_json_schema()
        assert "x" in schema["properties"]
        assert "args" not in schema["properties"]
        assert "kwargs" not in schema["properties"]
        assert flexible.invoke({"x": 42}) == 42


class TestToolDecoratorAsync:
    """Test @tool decorator on asynchronous coroutine functions."""

    def test_async_tool_decorator_attributes(self):
        @tool("async_greet", "Asynchronously greets a person")
        async def async_greet(name: str) -> str:
            return f"Async Hello, {name}!"

        assert isinstance(async_greet, Tool)
        assert async_greet.name == "async_greet"
        assert async_greet.description == "Asynchronously greets a person"
        assert async_greet.func is None
        assert async_greet.afunc is not None

    @pytest.mark.asyncio
    async def test_async_tool_decorator_ainvoke(self):
        @tool("async_fetch", "Fetches resource")
        async def async_fetch(url: str) -> str:
            await asyncio.sleep(0.001)
            return f"content from {url}"

        result = await async_fetch.ainvoke({"url": "https://example.com"})
        assert result == "content from https://example.com"

    def test_async_tool_decorator_invoke_raises(self):
        @tool("async_only", "Async only tool")
        async def async_only(val: str) -> str:
            return val

        with pytest.raises(
            NotImplementedError, match="does not implement synchronous invoke"
        ):
            async_only.invoke({"val": "hello"})

    @pytest.mark.asyncio
    async def test_async_tool_decorator_with_defaults(self):
        @tool("async_calc", "Async computation")
        async def async_calc(x: int, multiplier: int = 5) -> int:
            await asyncio.sleep(0.001)
            return x * multiplier

        assert await async_calc.ainvoke({"x": 10}) == 50
        assert await async_calc.ainvoke({"x": 10, "multiplier": 3}) == 30

    @pytest.mark.asyncio
    async def test_async_tool_concurrent_execution(self):
        @tool("async_delay", "Simulates async latency")
        async def async_delay(tag: str, delay: float = 0.01) -> str:
            await asyncio.sleep(delay)
            return f"done_{tag}"

        results = await asyncio.gather(
            async_delay.ainvoke({"tag": "a", "delay": 0.01}),
            async_delay.ainvoke({"tag": "b", "delay": 0.01}),
            async_delay.ainvoke({"tag": "c", "delay": 0.01}),
        )
        assert results == ["done_a", "done_b", "done_c"]


class TestToolConcurrencyAndThreadSafety:
    """Verify execution thread context for sync and async tools."""

    @pytest.mark.asyncio
    async def test_sync_tool_ainvoke_runs_in_worker_thread(self):
        main_thread_id = threading.get_ident()
        execution_thread_id = None

        @tool("thread_test", "Checks thread ID")
        def check_thread(dummy: int) -> int:
            nonlocal execution_thread_id
            execution_thread_id = threading.get_ident()
            return dummy

        await check_thread.ainvoke({"dummy": 1})
        assert execution_thread_id is not None
        assert execution_thread_id != main_thread_id

    @pytest.mark.asyncio
    async def test_async_tool_ainvoke_runs_in_event_loop_thread(self):
        main_thread_id = threading.get_ident()
        execution_thread_id = None

        @tool("async_thread_test", "Checks async thread ID")
        async def async_check_thread(dummy: int) -> int:
            nonlocal execution_thread_id
            execution_thread_id = threading.get_ident()
            return dummy

        await async_check_thread.ainvoke({"dummy": 1})
        assert execution_thread_id == main_thread_id
