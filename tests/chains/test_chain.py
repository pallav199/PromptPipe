from promptpipe.chains.sequential import Chain
from promptpipe.core.runnable import Runnable
from promptpipe.memory.buffer import ConversationBufferMemory
from typing import Any

class DummyRunnable(Runnable[dict[str, Any], str]):
    def invoke(self, input_data: dict[str, Any], **kwargs) -> str:
        history = input_data.get("history", "")
        return f"History: {history} | Input: {input_data.get('input', '')}"

def test_chain_with_memory():
    memory = ConversationBufferMemory(memory_key="history")
    runnable = DummyRunnable()
    chain = Chain(runnable=runnable, memory=memory, output_key="result")
    
    # First turn
    out1 = chain.invoke({"input": "first"})
    assert out1["result"] == "History:  | Input: first"
    
    # Second turn
    out2 = chain.invoke({"input": "second"})
    assert "Human: first" in out2["result"]
    assert "AI: History:  | Input: first" in out2["result"]
    assert "Input: second" in out2["result"]
