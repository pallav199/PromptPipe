## What

<!-- One or two sentences: what does this PR do? -->

## Why

<!-- The problem or motivation. Link issues if any. -->

## Checklist

- [ ] `ruff check promptpipe/ tests/ examples/` passes
- [ ] `black --check promptpipe/ tests/ examples/` passes
- [ ] `mypy promptpipe/ tests/ examples/` passes
- [ ] Tests added/updated; coverage stays ≥ 95% (`pytest --cov=promptpipe --cov-fail-under=95`)
- [ ] New behavior covered by offline (FakeLLM) tests, not live API calls
- [ ] CHANGELOG.md updated
