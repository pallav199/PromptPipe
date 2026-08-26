# Contributing to PromptPipe

Thanks for helping improve PromptPipe! This guide covers setup and the
quality bar every change must clear.

## Setup

```bash
git clone <your-fork>
cd Framework_project
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## The four quality gates

CI runs these on Python 3.11–3.13; run them locally before pushing:

```bash
ruff check promptpipe/ tests/ examples/
black --check promptpipe/ tests/ examples/
mypy promptpipe/ tests/ examples/
pytest --cov=promptpipe --cov-fail-under=95
```

All four must pass. Coverage has a hard floor of 95% — new code needs tests.

## Testing philosophy

- **Zero-token by default.** Unit tests use `FakeLLM` / `FakeEmbeddings` and
  never touch the network. If your feature needs a scripted response, script
  it — don't hit a real API.
- Live provider tests live in `tests/integration/`, marked
  `@pytest.mark.integration`, and skip without API keys. They cost money and
  are excluded from CI.
- Examples are smoke-tested offline in CI (`examples-smoke` job) — if you add
  an example, make sure it runs against the default fake provider.

## Design rules (see AGENT.md for the full rationale)

1. Every component implements `Runnable`; new pieces compose with `|`,
   `.stream()`, `.ainvoke()`, and `.astream()` out of the box. Async paths
   must never block the event loop on network or CPU-bound work.
2. Fail loud, fail early: validate at construction time, raise framework
   exceptions (`LLMFrameworkError` subtree), never silently degrade.
3. Interfaces first: define the ABC/Protocol, then the implementation.
4. Optional heavy dependencies stay optional extras (`[anthropic]`, `[openai]`,
   `[faiss]`) and are imported lazily.

## Pull requests

- Keep PRs focused: one feature or fix per PR.
- Add a CHANGELOG.md entry under the "Unreleased"/next-version heading.
- New public API needs docstrings (they drive the docs) and tests.
- Describe *why*, not just *what*, in the PR description.

## Reporting issues

Bug reports should include a minimal reproduction (ideally against FakeLLM so
it runs anywhere). See SECURITY.md for reporting vulnerabilities privately.
