# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.2.0] — 2026-08-26

### Changed
- **Async is now non-blocking end-to-end.** `RunnableSequence`, `Chain`, and
  `TrackedLanguageModel` implement native `ainvoke()`/`astream()`, and the
  default `agenerate()` offloads sync models to a worker thread — awaiting a
  chain no longer blocks the event loop on any component.
- `PromptTemplate` renders with Jinja `StrictUndefined`: a missing variable
  raises `LLMFrameworkError` instead of silently rendering as an empty
  string. Templates also run in an immutable sandbox, closing the SSTI door.
- OpenAI requests use `max_completion_tokens` (the current parameter name);
  passing `max_tokens=` per call forwards verbatim as a legacy escape hatch.
- Output parsers raise `OutputParsingError` (a `LLMFrameworkError`) carrying
  the raw output for debugging.

### Added
- Provider resilience knobs: `timeout=` and `max_retries=` on both provider
  wrappers, forwarded to the SDK clients.
- Granular error taxonomy under `ModelError`: `RateLimitError`,
  `ProviderUnavailableError`, `AuthenticationError`,
  `ContextLengthExceededError` — retryable vs fatal failures are now
  distinguishable by type.
- Streamed calls now report usage: both providers expose `last_usage` after
  streaming completes, and `UsageTracker.wrap(...)` records it.
- `UsageTracker` is thread-safe and supports opt-in cost estimation via a
  price table; `totals` includes `cost_usd`.
- Thread-safety across memory buffers and vector stores (ingestion can run
  concurrently with queries).
- `ReActAgent` guardrails: multi-line JSON `Action Input` parsing, observation
  truncation (`max_observation_chars`), and per-tool timeouts (`tool_timeout`).
- `JSONOutputParser` falls back to balanced-brace scanning, so prose-wrapped
  JSON like ``Sure! {"a": 1} hope that helps`` parses.
- `BaseVectorStore` ABC: third-party stores plug into `VectorStoreRetriever`
  without subclassing `InMemoryVectorStore`; stores gain `save()`/`load()`
  persistence (FAISS index rebuilt automatically).
- `FakeLLM` accepts a list of scripted responses (cycled per call) for
  multi-step agent tests.
- Memory classes accept explicit `input_key`/`output_key` instead of the
  first-string heuristic.
- Structured debug logging (`promptpipe.*` loggers): step timings in chains,
  provider call latency/tokens, agent iterations, tool failures.

## [0.1.0] — 2026-08

Initial release: Runnable composition (`|`), PromptTemplate, JSON/Pydantic
parsers, buffer + window memory, ReAct agent with tools, RAG stack
(load → split → embed → store → retrieve), Anthropic/OpenAI/Fake providers,
sync + async + streaming interfaces, UsageTracker, zero-token test suite.
