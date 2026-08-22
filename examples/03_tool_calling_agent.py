from promptpipe.models.fake import FakeLLM
from promptpipe.tools.builtin.calculator import calculator
from promptpipe.agents.react_agent import ReActAgent

class SmarterFakeLLM(FakeLLM):
    """A fake LLM that plays the ReAct game for our example."""
    def __init__(self):
        super().__init__()
        self.call_count = 0
        
    def generate(self, prompt: str, **kwargs) -> any:
        from promptpipe.core.language_model import LLMResult
        self.call_count += 1
        if self.call_count == 1:
            return LLMResult(content="I need to use the calculator.\nAction: calculator\nAction Input: {\"expression\": \"10 * 5\"}")
        else:
            return LLMResult(content="I now know the final answer\nFinal Answer: The result is 50")

def main():
    # 1. Initialize tools
    tools = [calculator]
    
    # 2. Initialize LLM
    llm = SmarterFakeLLM()
    
    # 3. Initialize Agent
    agent = ReActAgent(llm=llm, tools=tools)
    
    # 4. Run the agent
    print("Running Agent to calculate 10 * 5...")
    result = agent.invoke({"input": "What is 10 times 5?"})
    
    print("\n--- Final Result ---")
    print(result["output"])

if __name__ == "__main__":
    main()
