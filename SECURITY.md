# Security Policy

## Reporting a vulnerability

Please do **not** open a public issue for security problems. Report privately
to the maintainer via GitHub's "Report a vulnerability" button on this
repository's Security tab. Include a description, reproduction steps, and any
proof-of-concept. You can expect an initial response within a week.

## Scope notes

PromptPipe is a library that runs inside *your* application. A few boundaries
worth knowing:

- **Templates are code.** `PromptTemplate` renders in Jinja's immutable
  sandbox with `StrictUndefined`, but a template string is still executable
  logic — never pass untrusted input as the template itself.
- **Tools execute real functions.** Whatever you register as a tool runs with
  your application's privileges; the agent only controls when they're called.
  Validate inputs at the boundary if tools touch sensitive resources.
- **API keys** resolve from the environment (`.env` supported via
  python-dotenv). Keys are forwarded to SDK clients only and are never logged.
- **The bundled calculator tool** evaluates arithmetic through a strict AST
  whitelist — no name lookups, no attribute access, no calls.

## Supported versions

| Version | Supported |
|---------|-----------|
| 0.2.x   | yes       |
| < 0.2   | no        |
