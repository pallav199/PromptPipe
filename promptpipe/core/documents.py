from typing import Any

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A unit of text with associated metadata.

    This is the currency of the RAG pipeline: loaders produce Documents,
    splitters split them into smaller Documents (preserving metadata), and
    vector stores embed and retrieve them.
    """

    page_content: str = Field(description="The text content of the document")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary metadata (e.g., source file path, chunk index)",
    )
