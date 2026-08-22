class LLMFrameworkError(Exception):
    """Base exception for the framework.
    
    All custom exceptions raised by the framework should inherit from this base class,
    allowing users to easily catch framework-specific errors.
    """
    pass

class ModelError(LLMFrameworkError):
    """Exception raised for errors during LLM model generation.
    
    This includes API connection errors, authentication issues, or unexpected
    responses from the provider.
    """
    pass
