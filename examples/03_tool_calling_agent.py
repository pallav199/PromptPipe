from promptpipe.agents.react_agent import ReActAgent
from promptpipe.core.language_model import LLMResult
from promptpipe.models.factory import create_llm
from promptpipe.models.fake import FakeLLM
from promptpipe.tools.builtin.calculator import calculator


class SmarterFakeLLM(FakeLLM):
    """A fake LLM that plays the ReAct game for our example."""

    def __init__(self):
        super().__init__()
        self.call_count = 0

    def generate(self, prompt: str, **kwargs) -> LLMResult:
        self.call_count += 1
        if self.call_count == 1:
            return LLMResult(
                content='I need to use the calculator.\nAction: calculator\nAction Input: {"expression": "10 * 5"}'
            )
        else:
            return LLMResult(
                content="I now know the final answer\nFinal Answer: The result is 50"
            )


def main():
    # 1. Initialize tools
    tools = [calculator]

    # 2. Initialize LLM.
    # Offline: the scripted fake plays the ReAct game deterministically.
    # With PROMPTPIPE_PROVIDER=anthropic/openai, a real model reasons and
    # picks the tool itself — same agent code, only configuration differs.
    llm = create_llm(fake=SmarterFakeLLM())
    print(f"Provider: {type(llm).__name__}")

    # 3. Initialize Agent
    agent = ReActAgent(llm=llm, tools=tools)

    # 4. Run the agent
    print("\nRunning Agent to calculate 10 * 5...")
    result = agent.invoke({"input": "What is 10 times 5?"})

    print("\n--- Final Result ---")
    print(result["output"])


if __name__ == "__main__":
    main()
