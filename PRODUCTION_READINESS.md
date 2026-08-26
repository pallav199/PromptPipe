# PromptPipe — Production Readiness Assessment

*Assessed 2026-08-26 against the full source tree (v0.1.0).*
*Implementation status appended at the bottom (2026-08-26, v0.2.0).*

## Current state (what's already strong)

- **Quality gates green**: 121 tests passing, 96% coverage; `ruff`, `black`, `mypy` clean; CI matrix on Python 3.11–3.13 running all four gates.
- **Clean architecture**: universal `Runnable` protocol, provider wrappers with dependency-injectable clients, optional extras so the core install has zero SDK dependencies.
- **Fail-loud config**: unknown providers / missing keys raise `ConfigurationError` at construction time.
- **Zero-token testing**: fakes everywhere (`FakeLLM` scripted responses, deterministic `FakeEmbeddings`), integration tests opt-in via marker + key-gated skips.
- **Security-aware where it counts**: AST-whitelisted calculator tool, Pydantic-validated tool inputs, iteration-bounded agent loop.

The gaps below are grouped by priority.

---

## P0 — Must fix before serving real traffic

### 1. Async is broken at the composition level
`RunnableSequence` never overrides `ainvoke()`, so it inherits the default that calls the synchronous `.invoke()`. Verified: `chain.ainvoke()` executes every step — including an LLM call with native async available — **on the event-loop thread**. Under concurrent load in a server, one request blocks all others.
- Override `ainvoke()` in `RunnableSequence`, `Chain` to await each step's `ainvoke`.
- Add `astream()` alongside `stream()` for parity.
- `RunnableLambda.ainvoke` should offload sync functions with `asyncio.to_thread`.

### 2. Silent prompt rendering failure
`PromptTemplate("Hello {{ city }}").invoke({"name": "Ada"})` → `"Hello , welcome to "` — Jinja2's default undefined renders missing variables as empty strings. This violates the project's own "fail loud" rule and is the classic cause of garbage prompts reaching a real API.
- Use `jinja2.StrictUndefined` (or pre-validate required variables against the parsed template) and raise `LLMFrameworkError`.

### 3. No timeout / retry / backoff controls
Provider wrappers rely solely on SDK defaults (`max_retries=2`, no explicit timeout). Production needs:
- Exposed `timeout=` and `max_retries=` on both provider models, forwarded to clients.
- Finer-grained exceptions than one `ModelError`: at minimum distinguish retryable (429/5xx/timeout) from non-retryable (401/400/context-length) so callers can build policy. E.g. `RateLimitError`, `AuthenticationError`, `ContextLengthExceeded` under `ModelError`.
- Defensive `_usage()` normalization: both providers will crash with `AttributeError` if a response omits usage (some models/streaming paths do).

### 4. Thread-safety of shared state
Everything mutable is a plain attribute with no locking:
- `UsageTracker` counters (read-modify-write races across request threads).
- Memory classes' `chat_memory` lists (concurrent turns interleave/corrupt).
- `InMemoryVectorStore._index.add()` racing `similarity_search()` in `FaissVectorStore` during ingestion.
Add locks or document single-threaded scope explicitly; per-request tracker instances for serving.

### 5. Repo hygiene: ship what exists
- ~30 modified files + ~25 untracked files sit uncommitted on `master` while PRs target `main` — commit the work and reconcile branch names.
- Single-source the version (currently duplicated in `pyproject.toml` and `promptpipe/__init__.py`) to prevent drift.
- Ensure `.gitignore` covers `dist/`, `*.egg-info/`, caches (they exist locally).

---

## P1 — Should fix before calling it production-grade

### 6. Observability beyond token totals
No `logging` anywhere in the package, no tracing/callback system (acknowledged in roadmap). Minimum for ops:
- Structured logging with a library-level logger (`logging.getLogger("promptpipe")`) — never configure handlers, just emit.
- Run/span IDs + step timing in `RunnableSequence` (a lightweight callback hook covers this).
- Optional cost estimation in `UsageTracker` (model → $/1M tokens table) and model name captured per result.

### 7. Agent robustness
- `Action Input:` regex grabs a single line only — multi-line JSON arguments (very common with real LLMs) fail parsing. Parse to end-of-block or brace-balance instead.
- No cap on observation length: one huge tool output blows the context window. Truncate observations before appending to the scratchpad.
- No per-tool execution timeout — a hanging tool stalls the loop forever within its iteration budget.
- Consider native function-calling support (both provider SDKs have it) rather than text-protocol-only ReAct.

### 8. Parser resilience
`extract_json` fails when the LLM wraps bare JSON in prose (`Sure! {"a": 1} hope that helps` — verified raises). Add fallback: scan for the first balanced `{...}`/`[...]` block before giving up. Also consider a repair/retry hook.

### 9. Vector-store abstraction
`VectorStoreRetriever` type-hints the concrete `InMemoryVectorStore`; third-party stores must subclass it to be usable. Extract a `BaseVectorStore` ABC (`add_texts` / `similarity_search_with_score`) and depend on it. Also: no persistence story for either store — document it or add serialization (`to_disk`/`from_disk` at least).

### 10. Deprecation & API drift
`OpenAIChatModel` sends `max_tokens` — deprecated in favor of `max_completion_tokens` on newer OpenAI models; will break as models rotate. Pin defaults consciously and make `model_name` validation/config-driven.

### 11. CI hardening
- Enforce coverage: add `--cov-fail-under=95` to the pytest invocation.
- Execute the five examples with `FakeLLM` in a CI smoke job (examples currently can rot silently).
- mypy runs only on `promptpipe/` — extend to `tests/` and `examples/`.
- Add Dependabot/Renovate + a CodeQL (or pip-audit) workflow for supply-chain scanning.
- Test the lower bounds of dependency ranges occasionally (`pip install pydantic==2.7 ...` job).

---

## P2 — Polish for a mature release

| Item | Notes |
|---|---|
| Jinja sandboxing | Default `Template` env is unsandboxed. Fine while templates are developer-authored; switch to `SandboxedEnvironment` or document the SSTI boundary if templates ever become user-supplied. |
| Streaming usage accounting | `TrackedLanguageModel.stream()` records nothing by design; Anthropic's streaming API *does* deliver a final usage message — capture it so tracked streams report totals too. |
| `FakeLLM` scripting | Accept a list of canned responses (popped per call) — makes ReAct multi-step tests far cleaner. |
| `Chain` memory heuristics | `save_context` picks "the first string value" from inputs/outputs — brittle; allow explicit `input_key`/`output_key`. |
| Typed usage | `LLMResult.usage: dict[str, Any]` → a small typed model with `.get()` semantics that tolerates missing keys. |
| Batch embedding limits | `embed_documents` loops serially; real providers need batching + concurrency caps. |
| Docs set | `CONTRIBUTING.md`, `CHANGELOG.md`, `SECURITY.md`, issue/PR templates; API reference site (mkdocstrings fits the docstring quality already present). |
| Publishing | Release workflow: tag → build → PyPI publish via trusted publishing; version classifiers already claim 3.11–3.13. |
| Reproducible dev env | Lockfile (`uv.lock` or pinned constraints) for the dev extra so CI is bit-reproducible. |

---

## Suggested sequencing

1. **P0 items 1–2** (async composition, StrictUndefined) — small diffs, highest correctness payoff.
2. **P0 item 5** (commit/reconcile repo state) — do first actually; everything else lands on top.
3. **P0 items 3–4** (resilience knobs, thread-safety) — needed the moment anything serves concurrently.
4. **P1** in order: observability → agent/parser robustness → vector-store ABC → CI hardening.
5. **P2** opportunistically toward a 0.2/1.0 release.

---

## Implementation status (2026-08-26, v0.2.0)

All P0 and P1 items implemented; most P2 code items too. Gates: **171 tests
passing, 96% coverage (95% floor enforced), ruff/black/mypy clean across
`promptpipe/`, `tests/`, and `examples/`; all five examples smoke-run
offline; sdist+wheel build verified.**

| Item | Status |
|---|---|
| P0.1 Async composition | ✅ `RunnableSequence`/`Chain`/`TrackedLanguageModel` native `ainvoke`; `astream()` everywhere incl. native provider streams; defaults offload to threads (`asyncio.to_thread`) |
| P0.2 Silent prompt rendering | ✅ `StrictUndefined` + immutable sandboxed Jinja; missing vars raise `LLMFrameworkError` naming required vs provided |
| P0.3 Timeout/retry/error granularity | ✅ `timeout=`/`max_retries=` knobs; `RateLimitError`, `ProviderUnavailableError`, `AuthenticationError`, `ContextLengthExceededError`; defensive `_usage()` |
| P0.4 Thread-safety | ✅ Locks in tracker, both memories, both vector stores (ingestion vs query safe) |
| P0.5 Repo hygiene | ✅ Version single-sourced via setuptools dynamic attr (build verified at 0.2.0); gitignore already covered caches. ⚠️ Committing + master/main reconciliation left to the maintainer |
| P1.6 Observability | ✅ `promptpipe.*` loggers with step timings/run ids/provider latency; `LLMResult.model`; price-table cost estimation (`cost_usd`) |
| P1.7 Agent robustness | ✅ Multi-line & fenced JSON action inputs; observation truncation; tool timeouts; failures stay observations |
| P1.8 Parser resilience | ✅ Balanced-brace fallback (string-aware); `OutputParsingError` carries raw output |
| P1.9 Vector-store ABC | ✅ `BaseVectorStore` ABC; retriever decoupled; `save()`/`load()` persistence incl. FAISS index rebuild |
| P1.10 OpenAI drift | ✅ `max_completion_tokens` default; legacy `max_tokens=` verbatim escape hatch |
| P1.11 CI hardening | ✅ Coverage floor in CI; examples-smoke job; lower-bounds job; pip-audit job; mypy extended to tests+examples; CodeQL workflow; Dependabot |
| P2 Jinja sandbox | ✅ ImmutableSandboxedEnvironment |
| P2 Streaming usage | ✅ Both providers set `last_usage` after streams (OpenAI via `stream_options`, disableable for compat endpoints); tracked streams record it |
| P2 FakeLLM scripting | ✅ List of responses, cycled per call |
| P2 Memory keys | ✅ Explicit `input_key`/`output_key` |
| P2 Typed usage model | ⏸️ Skipped deliberately — dict stays public API; defensive access added instead |
| P2 Batch embedding limits | ⏸️ Deferred — no real embedding provider exists yet to cap |
| P2 Docs set | ✅ CHANGELOG / CONTRIBUTING / SECURITY / PR + issue templates |
| P2 Publishing | ✅ Tag-triggered release workflow with PyPI trusted publishing (needs one-time publisher config on PyPI) |
| P2 Reproducible dev env | ✅ Curated `constraints.txt` |

### Remaining follow-ups (not blocking)

1. **Commit the work** and reconcile `master` → `main`.
2. Configure the PyPI trusted publisher (repo Settings → Environments) before first tag.
3. Native function-calling agent mode (both SDKs support it; text-ReAct kept as default).
4. A real embeddings provider would make batch/concurrency caps meaningful.
