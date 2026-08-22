from promptpipe.core.runnable import Runnable
from typing import Any

class DummyRunnable(Runnable[str, str]):
    def __init__(self, suffix: str):
        self.suffix = suffix
        
    def invoke(self, input_data: str, **kwargs: Any) -> str:
        return f"{input_data}{self.suffix}"

def test_runnable_sequence():
    r1 = DummyRunnable("->A")
    r2 = DummyRunnable("->B")
    
    seq = r1 | r2
    result = seq.invoke("start")
    
    assert result == "start->A->B"
