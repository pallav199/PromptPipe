from typing import Any
from jinja2 import Template
from promptpipe.core.runnable import Runnable

class PromptTemplate(Runnable[dict[str, Any], str]):
    """A template for constructing prompts with variable substitution.
    
    Uses Jinja2 for formatting. Inherits from Runnable to allow piping
    directly into a language model.
    """
    
    def __init__(self, template: str):
        """Initialize the template.
        
        Args:
            template (str): The Jinja2 formatted template string.
        """
        self.template_str = template
        self.template = Template(template)
        
    def format(self, **kwargs: Any) -> str:
        """Format the template with the provided keyword arguments."""
        return self.template.render(**kwargs)
        
    def invoke(self, input_data: dict[str, Any], **kwargs: Any) -> str:
        """Execute the runnable by formatting the template with the input dictionary."""
        return self.format(**input_data)
