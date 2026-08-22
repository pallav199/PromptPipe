from promptpipe.agents.react_agent import ReActAgent
from promptpipe.tools.builtin.calculator import calculator
from promptpipe.models.fake import FakeLLM
from promptpipe.core.language_model import LLMResult

class MockReActLLM(FakeLLM):
    def __init__(self):
        super().__init__()
        self.step = 0
        
    def generate(self, prompt: str, **kwargs):
        self.step += 1
        if self.step == 1:
            return LLMResult(content="Action: calculator\nAction Input: {\"expression\": \"2 + 2\"}")
        else:
            return LLMResult(content="Final Answer: 4")

def test_react_agent():
    llm = MockReActLLM()
    agent = ReActAgent(llm=llm, tools=[calculator])
    
    result = agent.invoke({"input": "What is 2 + 2?"})
    assert result["output"] == "4"
    assert llm.step == 2
