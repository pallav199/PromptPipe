import asyncio
from unittest.mock import patch

import pytest

from promptpipe.agents.react_agent import ReActAgent
from promptpipe.core.language_model import BaseLanguageModel, LLMResult
from promptpipe.models.fake import FakeLLM
from promptpipe.tools.base import tool
from promptpipe.tools.builtin.calculator import calculator


class MockReActLLM(FakeLLM):
    def __init__(self):
        super().__init__()
        self.step = 0

    def generate(self, prompt: str, **kwargs):
        self.step += 1
        if self.step == 1:
            return LLMResult(
                content='Action: calculator\nAction Input: {"expression": "2 + 2"}'
            )
        else:
            return LLMResult(content="Final Answer: 4")


class AsyncMockLLM(BaseLanguageModel):
    """An asynchronous mock LLM."""

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.call_count = 0
        self.prompts: list[str] = []
        self.last_kwargs: dict = {}

    def generate(self, prompt: str, **kwargs) -> LLMResult:
        self.prompts.append(prompt)
        self.last_kwargs = kwargs
        resp = self.responses[self.call_count % len(self.responses)]
        self.call_count += 1
        return LLMResult(content=resp)

    async def agenerate(self, prompt: str, **kwargs) -> LLMResult:
        self.prompts.append(prompt)
        self.last_kwargs = kwargs
        resp = self.responses[self.call_count % len(self.responses)]
        self.call_count += 1
        return LLMResult(content=resp)


@tool(name="echo_big", description="returns a huge payload")
def echo_big(text: str) -> str:
    return text * 1000


# --- Synchronous Tests ---


def test_react_agent_sync():
    llm = MockReActLLM()
    agent = ReActAgent(llm=llm, tools=[calculator])

    result = agent.invoke({"input": "What is 2 + 2?"})
    assert result["output"] == "4"
    assert llm.step == 2


def test_react_agent_sync_string_input():
    llm = MockReActLLM()
    agent = ReActAgent(llm=llm, tools=[calculator])

    result = agent.invoke("What is 2 + 2?")
    assert result["output"] == "4"


def test_multi_line_json_action_input_parses():
    llm = FakeLLM(
        response=[
            (
                "Thought: I should calculate.\n"
                "Action: calculator\n"
                'Action Input: {\n  "expression": "(10 * 5) / 2"\n}'
            ),
            "Final Answer: 25",
        ]
    )
    agent = ReActAgent(llm=llm, tools=[calculator])
    result = agent.invoke({"input": "half of ten times five?"})
    assert result["output"] == "25"


def test_fenced_multiline_action_input_parses():
    llm = FakeLLM(
        response=[
            (
                "Action: calculator\nAction Input:\n```json\n"
                '{"expression": "3 + 4"}\n```'
            ),
            "Final Answer: 7",
        ]
    )
    agent = ReActAgent(llm=llm, tools=[calculator])
    assert agent.invoke({"input": "3+4"})["output"] == "7"


def test_oversized_observation_is_truncated():
    llm = FakeLLM(
        response=[
            'Action: echo_big\nAction Input: {"text": "x"}',
            "Final Answer: done",
        ]
    )
    agent = ReActAgent(llm=llm, tools=[echo_big], max_observation_chars=100)
    agent.invoke({"input": "go"})

    second_prompt = llm.prompts[1]
    assert "[truncated" in second_prompt
    assert "x" * 101 not in second_prompt


def test_tool_timeout_becomes_an_observation():
    import time

    @tool(name="slow", description="sleeps")
    def slow(seconds: float) -> str:
        time.sleep(seconds)
        return "woke up"

    llm = FakeLLM(
        response=[
            'Action: slow\nAction Input: {"seconds": 5}',
            "Final Answer: recovered",
        ]
    )
    agent = ReActAgent(llm=llm, tools=[slow], tool_timeout=0.2)
    result = agent.invoke({"input": "wake me"})

    assert result["output"] == "recovered"
    assert "timed out" in llm.prompts[1]


def test_unknown_tool_reports_error_without_crashing():
    llm = FakeLLM(response=['Action: nope\nAction Input: {"x": 1}', "Final Answer: ok"])
    agent = ReActAgent(llm=llm, tools=[calculator])
    result = agent.invoke({"input": "?"})

    assert result["output"] == "ok"
    assert "not found" in llm.prompts[1]


def test_invalid_action_input_retries_with_error_observation():
    llm = FakeLLM(
        response=[
            "Action: calculator\nAction Input: {broken json",
            "Final Answer: gave up",
        ]
    )
    agent = ReActAgent(llm=llm, tools=[calculator])
    result = agent.invoke({"input": "?"})

    assert result["output"] == "gave up"
    assert "Could not parse" in llm.prompts[-1]


def test_max_iterations_stops_the_loop():
    llm = FakeLLM(response="Thought: still thinking...")
    agent = ReActAgent(llm=llm, tools=[calculator], max_iterations=2)
    result = agent.invoke({"input": "?"})

    assert "max iterations" in result["output"]


# --- Asynchronous Tests (Milestone M3 Concurrency Hardening) ---


@pytest.mark.asyncio
async def test_react_agent_ainvoke_basic():
    """Test basic ainvoke loop with single tool call and final answer."""
    llm = AsyncMockLLM(
        responses=[
            'Action: calculator\nAction Input: {"expression": "6 * 7"}',
            "Final Answer: 42",
        ]
    )
    agent = ReActAgent(llm=llm, tools=[calculator])

    result = await agent.ainvoke({"input": "What is 6 * 7?"})
    assert result["output"] == "42"
    assert llm.call_count == 2
    assert "6 * 7" in llm.prompts[0]
    assert "42" in llm.prompts[1]


@pytest.mark.asyncio
async def test_react_agent_ainvoke_string_input():
    """Test ainvoke with direct string input instead of dict."""
    llm = AsyncMockLLM(
        responses=[
            'Action: calculator\nAction Input: {"expression": "100 / 4"}',
            "Final Answer: 25",
        ]
    )
    agent = ReActAgent(llm=llm, tools=[calculator])

    result = await agent.ainvoke("What is 100 / 4?")
    assert result["output"] == "25"


@pytest.mark.asyncio
async def test_react_agent_ainvoke_direct_final_answer():
    """Test ainvoke when LLM returns Final Answer on the very first turn without tools."""
    llm = AsyncMockLLM(responses=["Thought: I know this.\nFinal Answer: Paris"])
    agent = ReActAgent(llm=llm, tools=[calculator])

    result = await agent.ainvoke({"input": "Capital of France?"})
    assert result["output"] == "Paris"
    assert llm.call_count == 1


@pytest.mark.asyncio
async def test_react_agent_ainvoke_multistep_tool_calls():
    """Test multi-step ReAct chain: Step 1 (tool 1) -> Step 2 (tool 2) -> Step 3 (Final Answer)."""
    llm = AsyncMockLLM(
        responses=[
            (
                "Thought: First calculate 5 * 5\n"
                "Action: calculator\n"
                'Action Input: {"expression": "5 * 5"}'
            ),
            (
                "Thought: Now add 10\n"
                "Action: calculator\n"
                'Action Input: {"expression": "25 + 10"}'
            ),
            "Thought: I know the result.\nFinal Answer: 35",
        ]
    )
    agent = ReActAgent(llm=llm, tools=[calculator])

    result = await agent.ainvoke({"input": "What is (5 * 5) + 10?"})
    assert result["output"] == "35"
    assert llm.call_count == 3
    assert "25" in llm.prompts[1]
    assert "35" in llm.prompts[2]


@pytest.mark.asyncio
async def test_react_agent_ainvoke_with_async_tool():
    """Test agent execution with an async def tool (afunc / ainvoke)."""

    @tool(name="fetch_user", description="Fetch user info asynchronously")
    async def fetch_user(user_id: int) -> str:
        await asyncio.sleep(0.001)
        return f"User({user_id}, name='Alice')"

    llm = AsyncMockLLM(
        responses=[
            'Action: fetch_user\nAction Input: {"user_id": 42}',
            "Final Answer: Alice",
        ]
    )
    agent = ReActAgent(llm=llm, tools=[fetch_user])

    result = await agent.ainvoke({"input": "Who is user 42?"})
    assert result["output"] == "Alice"
    assert "User(42, name='Alice')" in llm.prompts[1]


@pytest.mark.asyncio
async def test_react_agent_ainvoke_async_tool_timeout():
    """Test that a hanging async tool times out cleanly and is converted to an observation."""

    @tool(name="slow_async_tool", description="Hangs for a long time")
    async def slow_async_tool(duration: float) -> str:
        await asyncio.sleep(duration)
        return "completed"

    llm = AsyncMockLLM(
        responses=[
            'Action: slow_async_tool\nAction Input: {"duration": 10.0}',
            (
                "Thought: The tool timed out, let me answer.\n"
                "Final Answer: Tool timed out as expected."
            ),
        ]
    )
    agent = ReActAgent(llm=llm, tools=[slow_async_tool], tool_timeout=0.05)

    result = await agent.ainvoke({"input": "Run slow tool"})
    assert result["output"] == "Tool timed out as expected."
    assert "timed out after 0.05s" in llm.prompts[1]


@pytest.mark.asyncio
async def test_react_agent_ainvoke_tool_exception_becomes_observation():
    """Test that tool exceptions are caught in _aexecute_tool and reported to LLM."""

    @tool(name="failing_tool", description="Always fails")
    async def failing_tool(param: str) -> str:
        raise ValueError("database connection refused")

    llm = AsyncMockLLM(
        responses=[
            'Action: failing_tool\nAction Input: {"param": "test"}',
            "Final Answer: Handled failure gracefully.",
        ]
    )
    agent = ReActAgent(llm=llm, tools=[failing_tool])

    result = await agent.ainvoke({"input": "Query DB"})
    assert result["output"] == "Handled failure gracefully."
    assert "Error executing tool: database connection refused" in llm.prompts[1]


@pytest.mark.asyncio
async def test_react_agent_ainvoke_unknown_tool():
    """Test that an unknown tool name produces an error observation."""
    llm = AsyncMockLLM(
        responses=[
            'Action: non_existent_tool\nAction Input: {"x": 1}',
            "Final Answer: Handled unknown tool.",
        ]
    )
    agent = ReActAgent(llm=llm, tools=[calculator])

    result = await agent.ainvoke({"input": "Run bad tool"})
    assert result["output"] == "Handled unknown tool."
    assert "Error: Tool 'non_existent_tool' not found." in llm.prompts[1]


@pytest.mark.asyncio
async def test_react_agent_ainvoke_malformed_json_retry():
    """Test that malformed JSON triggers format retry observation."""
    llm = AsyncMockLLM(
        responses=[
            "Action: calculator\nAction Input: {not-valid-json",
            'Action: calculator\nAction Input: {"expression": "2 + 3"}',
            "Final Answer: 5",
        ]
    )
    agent = ReActAgent(llm=llm, tools=[calculator])

    result = await agent.ainvoke({"input": "Calculate 2 + 3"})
    assert result["output"] == "5"
    assert "Could not parse Action and Action Input" in llm.prompts[1]


@pytest.mark.asyncio
async def test_react_agent_ainvoke_max_iterations():
    """Test that async loop halts when max_iterations is reached."""
    llm = AsyncMockLLM(
        responses=[
            "Thought: Thinking 1...",
            "Thought: Thinking 2...",
            "Thought: Thinking 3...",
        ]
    )
    agent = ReActAgent(llm=llm, tools=[calculator], max_iterations=2)

    result = await agent.ainvoke({"input": "Infinite loop question"})
    assert "max iterations" in result["output"]
    assert llm.call_count == 2


@pytest.mark.asyncio
async def test_react_agent_ainvoke_truncates_large_observation():
    """Test that large tool observations are truncated before feeding back into prompt."""
    llm = AsyncMockLLM(
        responses=[
            'Action: echo_big\nAction Input: {"text": "A"}',
            "Final Answer: Done",
        ]
    )
    agent = ReActAgent(llm=llm, tools=[echo_big], max_observation_chars=50)

    result = await agent.ainvoke({"input": "Big payload"})
    assert result["output"] == "Done"
    assert "[truncated 950 chars]" in llm.prompts[1]


@pytest.mark.asyncio
async def test_react_agent_ainvoke_kwargs_forwarding():
    """Test that extra kwargs are forwarded to llm.ainvoke."""
    llm = AsyncMockLLM(responses=["Final Answer: with kwargs"])
    agent = ReActAgent(llm=llm, tools=[])

    await agent.ainvoke({"input": "test"}, temperature=0.7, custom_flag=True)
    assert llm.last_kwargs.get("temperature") == 0.7
    assert llm.last_kwargs.get("custom_flag") is True


@pytest.mark.asyncio
async def test_react_agent_no_threadpool_in_async_tool_execution():
    """Verify that _aexecute_tool and ainvoke never instantiate ThreadPoolExecutor with async tools."""

    @tool(name="async_add", description="async addition")
    async def async_add(expression: str) -> str:
        return "2"

    llm = AsyncMockLLM(
        responses=[
            'Action: async_add\nAction Input: {"expression": "1 + 1"}',
            "Final Answer: 2",
        ]
    )
    agent = ReActAgent(llm=llm, tools=[async_add])

    with patch("concurrent.futures.ThreadPoolExecutor") as mock_pool:
        result = await agent.ainvoke({"input": "1 + 1"})
        assert result["output"] == "2"
        mock_pool.assert_not_called()


def test_react_agent_sync_tool_timeout_none():
    llm = MockReActLLM()
    agent = ReActAgent(llm=llm, tools=[calculator], tool_timeout=None)
    result = agent.invoke({"input": "What is 2 + 2?"})
    assert result["output"] == "4"


def test_react_agent_sync_tool_exception():
    @tool(name="fail_sync", description="fails sync")
    def fail_sync(x: str) -> str:
        raise ValueError("sync error")

    llm = FakeLLM(
        response=[
            'Action: fail_sync\nAction Input: {"x": "a"}',
            "Final Answer: recovered",
        ]
    )
    agent = ReActAgent(llm=llm, tools=[fail_sync])
    result = agent.invoke({"input": "run"})
    assert result["output"] == "recovered"
    assert "sync error" in llm.prompts[1]


def test_react_agent_sync_execute_tool_with_dict_arg():
    agent = ReActAgent(llm=FakeLLM(), tools=[calculator])
    obs = agent._execute_tool(calculator, {"expression": "3 + 3"})
    assert obs == "6"


@pytest.mark.asyncio
async def test_react_agent_async_tool_timeout_none():
    llm = AsyncMockLLM(
        responses=[
            'Action: calculator\nAction Input: {"expression": "7 * 7"}',
            "Final Answer: 49",
        ]
    )
    agent = ReActAgent(llm=llm, tools=[calculator], tool_timeout=None)
    result = await agent.ainvoke({"input": "What is 7 * 7?"})
    assert result["output"] == "49"


@pytest.mark.asyncio
async def test_react_agent_async_execute_tool_with_dict_arg():
    agent = ReActAgent(llm=FakeLLM(), tools=[calculator])
    obs = await agent._aexecute_tool(calculator, {"expression": "4 * 4"})
    assert obs == "16"


@pytest.mark.asyncio
async def test_react_agent_async_fallback_for_tool_without_ainvoke():
    class OldTool:
        name = "old_tool"

        def invoke(self, args: dict) -> str:
            return f"old: {args.get('val')}"

    agent = ReActAgent(llm=FakeLLM(), tools=[])
    obs = await agent._aexecute_tool(OldTool(), "old_tool", {"val": "123"})
    assert obs == "old: 123"


def test_react_agent_constructor_validation():
    llm = FakeLLM()
    with pytest.raises(ValueError, match="max_iterations"):
        ReActAgent(llm=llm, tools=[], max_iterations=0)

    with pytest.raises(ValueError, match="max_observation_chars"):
        ReActAgent(llm=llm, tools=[], max_observation_chars=-1)

    with pytest.raises(ValueError, match="tool_timeout"):
        ReActAgent(llm=llm, tools=[], tool_timeout=0)


@pytest.mark.asyncio
async def test_react_agent_astream():
    llm = AsyncMockLLM(responses=["Final Answer: streamed answer"])
    agent = ReActAgent(llm=llm, tools=[])
    chunks = [chunk async for chunk in agent.astream({"input": "test"})]
    assert len(chunks) == 1
    assert chunks[0]["output"] == "streamed answer"


def test_react_agent_flexible_input_keys():
    llm = FakeLLM(response="Final Answer: done")
    agent = ReActAgent(llm=llm, tools=[])

    assert agent.invoke({"question": "what is x?"})["output"] == "done"
    assert "what is x?" in llm.prompts[-1]

    assert agent.invoke({"query": "search query"})["output"] == "done"
    assert "search query" in llm.prompts[-1]


def test_agents_package_exports():
    from promptpipe.agents import BaseAgent
    from promptpipe.agents import ReActAgent as ExportedReActAgent

    assert ExportedReActAgent is ReActAgent
    assert issubclass(ReActAgent, BaseAgent)
