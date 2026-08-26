from pathlib import Path

from promptpipe.core.documents import Document
from promptpipe.document_loaders.base import BaseDocumentLoader


class TextLoader(BaseDocumentLoader):
    """Loads a plain-text or markdown file as a single Document.

    The file's path is recorded in metadata under "source" so chunks remain
    traceable back to their origin after splitting.
    """

    def __init__(self, file_path: str | Path, encoding: str = "utf-8"):
        """Initialize the loader.

        Args:
            file_path: Path to a .txt/.md file to read.
            encoding: Text encoding used to read the file.
        """
        self.file_path = Path(file_path)
        self.encoding = encoding

    def load(self) -> list[Document]:
        """Read the file and return its contents as one Document."""
        if not self.file_path.is_file():
            raise FileNotFoundError(f"File not found: {self.file_path}")

        text = self.file_path.read_text(encoding=self.encoding)
        return [
            Document(
                page_content=text,
                metadata={"source": str(self.file_path)},
            )
        ]
