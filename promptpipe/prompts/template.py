from typing import Any

from jinja2 import Environment, StrictUndefined, UndefinedError, meta
from jinja2.sandbox import ImmutableSandboxedEnvironment

from promptpipe.core.exceptions import LLMFrameworkError
from promptpipe.core.runnable import Runnable

# Immutable-sandboxed + strict: templates cannot mutate or reach unsafe
# attributes (closing the server-side-template-injection door if a template
# string ever originates from user input), and missing variables raise at
# render time instead of silently rendering as empty strings — a
# half-rendered prompt reaching a real API is far worse than a loud failure.
_ENVIRONMENT = ImmutableSandboxedEnvironment(undefined=StrictUndefined)


class PromptTemplate(Runnable[dict[str, Any], str]):
    """A template for constructing prompts with variable substitution.

    Uses Jinja2 for formatting. Inherits from Runnable to allow piping
    directly into a language model.

    Rendering is fail-loud: a variable referenced by the template but absent
    from the input raises :class:`LLMFrameworkError` instead of rendering as
    an empty string.
    """

    def __init__(self, template: str):
        """Initialize the template.

        Args:
            template (str): The Jinja2 formatted template string.
        """
        self.template_str = template
        self.template = _ENVIRONMENT.from_string(template)

    def format(self, **kwargs: Any) -> str:
        """Format the template with the provided keyword arguments.

        Raises:
            LLMFrameworkError: If the template references a variable that was
                not supplied (or accessed an attribute on an undefined value).
        """
        try:
            return self.template.render(**kwargs)
        except UndefinedError as e:
            raise LLMFrameworkError(
                f"PromptTemplate is missing a variable: {e.message}. "
                f"Template requires {sorted(self.variables())}, got {sorted(kwargs)}."
            ) from e

    def invoke(self, input_data: dict[str, Any], **kwargs: Any) -> str:
        """Execute the runnable by formatting the template with the input dictionary."""
        return self.format(**input_data)

    def variables(self) -> set[str]:
        """Return the names of all variables this template references."""
        return set(
            meta.find_undeclared_variables(Environment().parse(self.template_str))
        )
