from promptpipe.models.fake import FakeLLM

def test_fake_llm_generation():
    llm = FakeLLM(response="Hello World")
    result = llm.invoke("Say hi")
    
    assert result.content == "Hello World"
    assert "prompt_tokens" in result.usage
    assert "completion_tokens" in result.usage
    
    # Test Runnable piping
    from promptpipe.core.runnable import Runnable
    from typing import Any
    
    class Parser(Runnable):
        def invoke(self, input_data, **kwargs: Any) -> str:
            return input_data.content.upper()
            
    chain = llm | Parser()
    assert chain.invoke("Say hi") == "HELLO WORLD"
