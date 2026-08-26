import threading

import pytest

from promptpipe.memory.buffer import ConversationBufferMemory
from promptpipe.memory.window import ConversationBufferWindowMemory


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


def test_explicit_input_and_output_keys_beat_the_heuristic():
    """When inputs hold several strings, the declared keys decide what is stored."""
    memory = ConversationBufferMemory(
        input_key="question", output_key="text", memory_key="history"
    )

    memory.save_context(
        {"question": "What?", "noise": "ignore me"},
        {"text": "Because.", "also_noise": "skip"},
    )

    history = memory.load_memory_variables({})["history"]
    assert "Human: What?" in history
    assert "AI: Because." in history
    assert "ignore" not in history
    assert "skip" not in history


def test_concurrent_saves_do_not_lose_turns():
    """Parallel save_context calls must all land (no lost-update race)."""
    memory = ConversationBufferWindowMemory(k=100)
    threads = [
        threading.Thread(
            target=memory.save_context, args=({"q": f"q{i}"}, {"a": f"a{i}"})
        )
        for i in range(20)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    history = memory.load_memory_variables({})["history"]
    stored = [line.split(": ", 1)[1] for line in history.splitlines()]
    assert sorted(stored) == sorted(
        [f"q{i}" for i in range(20)] + [f"a{i}" for i in range(20)]
    )


def test_window_memory_k_must_be_positive():
    with pytest.raises(ValueError):
        ConversationBufferWindowMemory(k=0)
