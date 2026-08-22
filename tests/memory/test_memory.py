from promptpipe.memory.buffer import ConversationBufferMemory

def test_conversation_buffer_memory():
    memory = ConversationBufferMemory(memory_key="history")
    
    # Test empty memory
    vars = memory.load_memory_variables({})
    assert vars["history"] == ""
    
    # Save context
    memory.save_context({"user_input": "Hi"}, {"output": "Hello there!"})
    
    # Check loaded memory
    vars = memory.load_memory_variables({})
    assert "Human: Hi" in vars["history"]
    assert "AI: Hello there!" in vars["history"]
    
    # Clear memory
    memory.clear()
    vars = memory.load_memory_variables({})
    assert vars["history"] == ""
