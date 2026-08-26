"""Tests for ConversationBufferWindowMemory: bounded conversation history."""

import pytest

from promptpipe.memory.base import BaseMemory
from promptpipe.memory.buffer import ConversationBufferMemory
from promptpipe.memory.window import ConversationBufferWindowMemory


def _turn(memory: BaseMemory, user: str, ai: str) -> None:
    memory.save_context({"input": user}, {"output": ai})


def test_recent_exchanges_are_kept_verbatim() -> None:
    memory = ConversationBufferWindowMemory(k=2)
    _turn(memory, "Hi", "Hello!")
    _turn(memory, "Bye", "Goodbye!")

    history = memory.load_memory_variables({})["history"]
    assert "Human: Hi" in history
    assert "AI: Hello!" in history
    assert "Human: Bye" in history
    assert "AI: Goodbye!" in history


def test_exchanges_beyond_the_window_are_dropped() -> None:
    memory = ConversationBufferWindowMemory(k=1)
    _turn(memory, "first question", "first answer")
    _turn(memory, "second question", "second answer")

    history = memory.load_memory_variables({})["history"]
    assert "first" not in history
    assert "second question" in history
    assert "second answer" in history


def test_stored_state_itself_stays_bounded() -> None:
    """The point of the window is bounding growth — not just hiding it at load."""
    memory = ConversationBufferWindowMemory(k=2)
    for i in range(50):
        _turn(memory, f"q{i}", f"a{i}")

    assert len(memory.chat_memory) == 4  # 2 exchanges x (human + ai)


def test_format_matches_buffer_memory() -> None:
    """Downstream prompts must not care which memory variant is injected."""
    buffered = ConversationBufferMemory()
    windowed = ConversationBufferWindowMemory(k=10)
    for mem in (buffered, windowed):
        _turn(mem, "Hello", "Hi there")

    assert (
        windowed.load_memory_variables({})["history"]
        == buffered.load_memory_variables({})["history"]
        == "Human: Hello\nAI: Hi there"
    )


def test_custom_memory_key() -> None:
    memory = ConversationBufferWindowMemory(k=3, memory_key="chat_log")
    assert memory.load_memory_variables({}) == {"chat_log": ""}


def test_clear_resets_history() -> None:
    memory = ConversationBufferWindowMemory(k=2)
    _turn(memory, "Hi", "Hello!")
    memory.clear()
    assert memory.load_memory_variables({})["history"] == ""
    assert memory.chat_memory == []


def test_invalid_k_fails_loud() -> None:
    with pytest.raises(ValueError, match="k"):
        ConversationBufferWindowMemory(k=0)
