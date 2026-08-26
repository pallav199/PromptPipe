---
name: Bug report
about: Something in promptpipe doesn't work as documented
labels: bug
---

**Describe the bug**
A clear description of what went wrong.

**Reproduction**
Minimal code that reproduces it — ideally against `FakeLLM` so it runs
anywhere without API keys:

```python
from promptpipe import FakeLLM, PromptTemplate

chain = PromptTemplate("...") | FakeLLM()
```

**Expected behavior**
What you expected to happen.

**Environment**
- promptpipe version:
- Python version:
- Provider (fake/anthropic/openai), if relevant:
