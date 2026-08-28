"""PromptPipe: a minimal, from-scratch LLM orchestration framework.

Compose LLM applications from pipe-able building blocks::

    from promptpipe import FakeLLM, PromptTemplate, create_llm

    llm = create_llm()  # provider chosen by PROMPTPIPE_PROVIDER (.env)
    chain = PromptTemplate("Tell me a joke about {{ topic }}") | llm
    print(chain.invoke({"topic": "ducks"}).content)

Every component implements the :class:`Runnable` protocol, so any two pieces
compose with ``|`` — synchronously, asynchronously, and streamed. Provider
SDKs (anthropic/openai) are optional extras; fake mode works with the core
install alone.
"""

from promptpipe.agents.base import BaseAgent
from promptpipe.agents.react_agent import ReActAgent
from promptpipe.chains.sequential import Chain
from promptpipe.core.documents import Document
from promptpipe.core.exceptions import (
    AuthenticationError,
    ConfigurationError,
    ContextLengthExceededError,
    LLMFrameworkError,
    ModelError,
    OutputParsingError,
    ProviderUnavailableError,
    RateLimitError,
)
from promptpipe.core.language_model import BaseLanguageModel, LLMResult
from promptpipe.core.runnable import (
    Runnable,
    RunnableLambda,
    RunnableSequence,
    coerce_runnable,
)
from promptpipe.core.usage import UsageTracker
from promptpipe.document_loaders.text_loader import TextLoader
from promptpipe.embeddings.base import BaseEmbeddings
from promptpipe.embeddings.fake import FakeEmbeddings
from promptpipe.embeddings.openai import OpenAIEmbeddings
from promptpipe.memory.base import BaseMemory
from promptpipe.memory.buffer import ConversationBufferMemory
from promptpipe.memory.window import ConversationBufferWindowMemory
from promptpipe.models.factory import create_embeddings, create_llm
from promptpipe.models.fake import FakeLLM
from promptpipe.parsers.base import BaseOutputParser
from promptpipe.parsers.json_parser import JSONOutputParser
from promptpipe.parsers.pydantic_parser import PydanticOutputParser
from promptpipe.prompts.template import PromptTemplate
from promptpipe.retrievers.vectorstore_retriever import VectorStoreRetriever
from promptpipe.text_splitters.recursive_splitter import (
    RecursiveCharacterTextSplitter,
)
from promptpipe.tools.base import Tool, tool
from promptpipe.vectorstores.base import BaseVectorStore
from promptpipe.vectorstores.in_memory import InMemoryVectorStore

__version__ = "0.2.0"

__all__ = [
    "AuthenticationError",
    "BaseAgent",
    "BaseEmbeddings",
    "BaseLanguageModel",
    "BaseMemory",
    "BaseOutputParser",
    "BaseVectorStore",
    "Chain",
    "ConfigurationError",
    "ContextLengthExceededError",
    "ConversationBufferMemory",
    "ConversationBufferWindowMemory",
    "Document",
    "FakeEmbeddings",
    "FakeLLM",
    "InMemoryVectorStore",
    "JSONOutputParser",
    "LLMFrameworkError",
    "LLMResult",
    "ModelError",
    "OpenAIEmbeddings",
    "OutputParsingError",
    "PromptTemplate",
    "ProviderUnavailableError",
    "PydanticOutputParser",
    "RateLimitError",
    "ReActAgent",
    "RecursiveCharacterTextSplitter",
    "Runnable",
    "RunnableLambda",
    "RunnableSequence",
    "TextLoader",
    "Tool",
    "UsageTracker",
    "VectorStoreRetriever",
    "__version__",
    "coerce_runnable",
    "create_embeddings",
    "create_llm",
    "tool",
]
