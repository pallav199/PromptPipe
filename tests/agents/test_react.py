from promptpipe.agents.react_agent import ReActAgent
from promptpipe.core.language_model import LLMResult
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


def test_react_agent():
    llm = MockReActLLM()
    agent = ReActAgent(llm=llm, tools=[calculator])

    result = agent.invoke({"input": "What is 2 + 2?"})
    assert result["output"] == "4"
    assert llm.step == 2


class ScriptedLLM(FakeLLM):
    """Returns each scripted response once, in order."""

    def __init__(self, responses):
        super().__init__(response=responses)


def test_multi_line_json_action_input_parses():
    """Models emit pretty-printed JSON args; the parser must accept them."""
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


@tool(name="echo_big", description="returns a huge payload")
def echo_big(text: str) -> str:
    return text * 1000


def test_oversized_observation_is_truncated():
    llm = FakeLLM(
        response=[
            'Action: echo_big\nAction Input: {"text": "x"}',
            "Final Answer: done",
        ]
    )
    agent = ReActAgent(llm=llm, tools=[echo_big], max_observation_chars=100)

    agent.invoke({"input": "go"})

    # The second prompt must contain a truncated observation, not the full one.
    second_prompt = llm.prompts[1]
    assert "[truncated" in second_prompt
    assert "x" * 101 not in second_prompt  # only 100 chars of it survive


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
