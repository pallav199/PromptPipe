from promptpipe.chains.sequential import Chain
from promptpipe.core.language_model import LLMResult
from promptpipe.core.runnable import Runnable
from promptpipe.memory.buffer import ConversationBufferMemory
from promptpipe.models.factory import create_llm
from promptpipe.models.fake import FakeLLM
from promptpipe.prompts.template import PromptTemplate


class SimpleTextExtractor(Runnable[LLMResult, str]):
    def invoke(self, input_data: LLMResult, **kwargs) -> str:
        return input_data.content


def main():
    # 1. Initialize components.
    # Provider comes from configuration (PROMPTPIPE_PROVIDER); the scripted
    # fake only runs when no real provider is configured.
    template = PromptTemplate(
        "The following is a conversation with an AI assistant.\n\n"
        "{{ history }}\n"
        "Human: {{ user_input }}\n"
        "AI:"
    )

    llm = create_llm(fake=FakeLLM(response="I'm a helpful AI assistant."))
    print(f"Provider: {type(llm).__name__}")

    memory = ConversationBufferMemory(memory_key="history")

    # sequence: prompt -> llm -> get content string
    runnable_seq = template | llm | SimpleTextExtractor()

    # 2. Wrap in a Chain to handle memory automatically
    chain = Chain(runnable=runnable_seq, memory=memory)

    # 3. Simulate conversation
    print("--- Turn 1 ---")
    res1 = chain.invoke({"user_input": "Hello! Who are you?"})
    print("AI Output:", res1["output"])

    # Offline-only: force a different canned reply so turn 2 visibly shows the
    # retained context. A real provider answers from the history by itself.
    if isinstance(llm, FakeLLM):
        llm.response = "I remember we just said hello!"

    print("\n--- Turn 2 ---")
    res2 = chain.invoke({"user_input": "Do you remember what I just said?"})
    print("AI Output:", res2["output"])

    print("\n--- Memory Buffer Status ---")
    print(memory.load_memory_variables({}))


if __name__ == "__main__":
    main()
