
# AGENT.md — Building a LangChain-style Framework from Scratch

## 1. Purpose

This file is the operating guide for any agent (human or AI) working on this repository. The goal of this project is to build a **minimal, well-architected LLM orchestration framework** — a from-scratch reimplementation of the core ideas behind LangChain — to deeply understand how these systems work internally, and to produce a portfolio-grade artifact.

This is **not** a wrapper around LangChain. No LangChain imports anywhere in this codebase. Every abstraction is designed and implemented independently, even if the naming conventions are deliberately familiar for learning purposes.

## 2. Design Philosophy

- **Composability over completeness.** Fewer abstractions that combine cleanly beat many abstractions that don't. LangChain's core power comes from a handful of interfaces (Runnable, Chain, Tool, Memory) that compose — replicate that principle, not every feature.
- **Interfaces first, implementations second.** Define the abstract contract (Python `Protocol` or `ABC`) before writing a concrete class. This keeps the framework provider-agnostic (OpenAI, Anthropic, local models should all be swappable).
- **No hidden magic.** Avoid deeply nested metaclasses or reflection tricks. Prefer explicit composition over implicit behavior — this is a learning project, and readability matters more than cleverness.
- **Fail loud, fail early.** Validate inputs (via Pydantic) at construction time, not deep inside a chain execution three calls later.
- **Everything is testable in isolation.** Every component (LLM wrapper, PromptTemplate, Chain, Tool, Memory, Retriever) must work with a fake/mock backend so tests never require real API calls or cost tokens.

## 3. Core Abstractions to Implement

Build in this order — each layer depends on the one before it:

1. **`BaseLanguageModel`** — abstract interface with a `.generate(prompt: str, **kwargs) -> LLMResult` method. Start with a `FakeLLM` (for tests) and one real provider wrapper (e.g. `AnthropicChatModel` or `OpenAIChatModel`).
2. **`PromptTemplate`** — templated string with variable substitution (use Jinja2 or Python `string.Template`) and `.format(**kwargs) -> str`.
3. **`OutputParser`** — takes raw LLM text and coerces it into structured data (e.g. `PydanticOutputParser`, `JSONOutputParser`).
4. **`Runnable`** — the universal composable unit. Every core class (LLM, PromptTemplate, OutputParser, Chain) implements `Runnable` with `.invoke(input) -> output`. This is what enables the `prompt | llm | parser` pipe-chaining syntax via `__or__` overloading.
5. **`Memory`** — abstract interface for conversation state (`ConversationBufferMemory` as the first concrete implementation).
6. **`Chain`** — a sequence of `Runnable`s executed in order, with memory injection between steps.
7. **`Tool`** — a callable with a name, description, and typed input schema (Pydantic model), so it can be described to an LLM for function-calling / tool-use.
8. **`Agent`** — a loop that: (a) asks the LLM to pick a tool + arguments given the user goal and available tools, (b) executes the tool, (c) feeds the result back, (d) repeats until a stopping condition. Implement the ReAct-style loop before anything fancier.
9. **`DocumentLoader` / `TextSplitter`** — ingest raw text/files into chunked `Document` objects.
10. **`Embeddings` + `VectorStore` + `Retriever`** — embedding interface, a simple in-memory vector store (cosine similarity, no external DB needed initially), and a retriever that wraps it as a `Runnable`.

Do not start Agents (step 8) before Chains (step 6) and Tools (step 7) are solid and tested. Do not start RAG (steps 9–10) before the rest of the pipeline works end-to-end with a trivial example.

## 4. Directory Structure

```
llmframework/
├── core/
│   ├── runnable.py          # Base Runnable class + | operator
│   ├── language_model.py    # BaseLanguageModel, LLMResult
│   └── exceptions.py
├── models/
│   ├── fake.py               # FakeLLM for testing
│   ├── anthropic.py          # Real provider wrapper
│   └── openai.py
├── prompts/
│   └── template.py           # PromptTemplate
├── parsers/
│   ├── base.py
│   ├── json_parser.py
│   └── pydantic_parser.py
├── memory/
│   ├── base.py
│   └── buffer.py
├── chains/
│   └── sequential.py
├── tools/
│   ├── base.py                # Tool, @tool decorator
│   └── builtin/               # calculator, web search stub, etc.
├── agents/
│   ├── base.py
│   └── react_agent.py
├── document_loaders/
│   └── text_loader.py
├── text_splitters/
│   └── recursive_splitter.py
├── embeddings/
│   ├── base.py
│   └── fake.py
├── vectorstores/
│   └── in_memory.py
├── retrievers/
│   └── vectorstore_retriever.py
├── tests/
│   └── (mirrors the package structure above)
└── examples/
    ├── 01_simple_chain.py
    ├── 02_memory_chatbot.py
    ├── 03_tool_calling_agent.py
    └── 04_rag_pipeline.py
```

## 5. Coding Conventions

- **Python version:** 3.11+ (use modern type hints — `list[str]`, `X | None`, no `typing.List`).
- **Data validation:** Pydantic v2 for every schema-like object (Tool input schemas, structured output, config objects).
- **Typing:** every public function/method fully type-hinted. Run `mypy` in CI/pre-commit.
- **Style:** `black` for formatting, `ruff` for linting. No manual style debates — if the linter allows it, it's fine.
- **Naming:** mirror the mental model, not necessarily LangChain's exact names — clarity for the person maintaining this beats trivia-matching an existing library.
- **Docstrings:** every public class and method gets a one-paragraph docstring explaining *why* it exists, not just what it does.
- **No global state.** No module-level singletons for LLM clients, memory, or vector stores — everything is passed in explicitly (dependency injection over magic imports).

## 6. Testing Requirements

- Framework: `pytest` + `pytest-cov`.
- Every core abstraction needs a fake/mock implementation (`FakeLLM`, `FakeEmbeddings`) so the full test suite runs with zero API calls and zero cost.
- Target ≥80% coverage on `core/`, `chains/`, and `agents/` before moving to the next milestone.
- Integration tests that hit a real LLM provider go in a separate `tests/integration/` folder, skipped by default (marked `@pytest.mark.integration`), and only run manually or in a gated CI job.

## 7. Milestone Roadmap

| Phase | Deliverable | Definition of Done |
|---|---|---|
| 1 | `Runnable` + `BaseLanguageModel` + `FakeLLM` | Can `.invoke()` a fake LLM and get a deterministic response |
| 2 | `PromptTemplate` + `OutputParser` + pipe chaining (`prompt \| llm \| parser`) | `examples/01_simple_chain.py` runs end-to-end |
| 3 | `Memory` + `Chain` | `examples/02_memory_chatbot.py` holds a 3-turn conversation with context retained |
| 4 | `Tool` + `Agent` (ReAct loop) | `examples/03_tool_calling_agent.py` correctly picks and calls a calculator tool |
| 5 | `DocumentLoader` + `TextSplitter` + `Embeddings` + `InMemoryVectorStore` + `Retriever` | `examples/04_rag_pipeline.py` answers a question grounded in a loaded document |
| 6 | Real provider wrapper (Anthropic and/or OpenAI) swapped in for `FakeLLM` in all examples | Same examples run against a real model with no code changes outside config |
| 7 (stretch) | Streaming support, async `Runnable.ainvoke()`, a second VectorStore backend (e.g. FAISS or Chroma) | Optional — only after phases 1–6 are solid |

## 8. What NOT to Do

- Do not import or depend on `langchain`, `langchain_core`, or any of its packages anywhere in this repo — the entire point is building it from first principles.
- Do not over-engineer the plugin/registry system before there are at least 3 real concrete implementations of a given interface. Premature abstraction is the most common failure mode when cloning a mature framework.
- Do not skip the `FakeLLM`/`FakeEmbeddings` path — real-API-only tests make the framework impossible to iterate on quickly and burn tokens.
- Do not implement Agents before Chains and Tools are independently tested — debugging an agent loop on top of broken primitives wastes far more time than it saves.

## 9. Working Agreement for the Agent

When picking up work in this repo:
1. Check which milestone (Section 7) is currently in progress before writing new code.
2. Write the interface/abstract class and its test file before the concrete implementation.
3. Add a corresponding example script under `examples/` once a milestone's core classes are working, so progress is always demonstrable end-to-end, not just unit-tested in isolation.
4. Keep `requirements.txt` in sync with any new dependency — do not add a package without a one-line comment explaining why it's needed.
