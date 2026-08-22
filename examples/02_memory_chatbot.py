from promptpipe.models.fake import FakeLLM
from promptpipe.prompts.template import PromptTemplate
from promptpipe.memory.buffer import ConversationBufferMemory
from promptpipe.chains.sequential import Chain
from promptpipe.core.runnable import Runnable
from promptpipe.core.language_model import LLMResult

class SimpleTextExtractor(Runnable[LLMResult, str]):
    def invoke(self, input_data: LLMResult, **kwargs) -> str:
        return input_data.content

def main():
    # 1. Initialize components
    template = PromptTemplate(
        "The following is a conversation with an AI assistant.\n\n"
        "{{ history }}\n"
        "Human: {{ user_input }}\n"
        "AI:"
    )
    
    # We'll mock the LLM to output predictable responses
    llm = FakeLLM(response="I'm a helpful AI assistant.")
    
    memory = ConversationBufferMemory(memory_key="history")
    
    # sequence: prompt -> llm -> get content string
    runnable_seq = template | llm | SimpleTextExtractor()
    
    # 2. Wrap in a Chain to handle memory automatically
    chain = Chain(runnable=runnable_seq, memory=memory)
    
    # 3. Simulate conversation
    print("--- Turn 1 ---")
    res1 = chain.invoke({"user_input": "Hello! Who are you?"})
    print("AI Output:", res1["output"])
    
    # For testing, let's swap the fake response so we can see the change
    llm.response = "I remember we just said hello!"
    
    print("\n--- Turn 2 ---")
    res2 = chain.invoke({"user_input": "Do you remember what I just said?"})
    print("AI Output:", res2["output"])
    
    print("\n--- Memory Buffer Status ---")
    print(memory.load_memory_variables({}))

if __name__ == "__main__":
    main()
