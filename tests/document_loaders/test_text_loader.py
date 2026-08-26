import pytest

from promptpipe.core.documents import Document
from promptpipe.document_loaders.text_loader import TextLoader


@pytest.fixture
def text_file(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text("Hello RAG world.\nSecond line here.", encoding="utf-8")
    return path


class TestDocument:
    def test_defaults_to_empty_metadata(self):
        doc = Document(page_content="hi")
        assert doc.metadata == {}

    def test_metadata_is_optional_dict(self):
        doc = Document(page_content="hi", metadata={"source": "x.txt"})
        assert doc.metadata["source"] == "x.txt"


class TestTextLoader:
    def test_loads_file_as_single_document(self, text_file):
        docs = TextLoader(text_file).load()
        assert len(docs) == 1
        assert "Hello RAG world." in docs[0].page_content

    def test_records_source_in_metadata(self, text_file):
        docs = TextLoader(text_file).load()
        assert docs[0].metadata["source"] == str(text_file)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            TextLoader(tmp_path / "nope.txt").load()

    def test_custom_encoding(self, tmp_path):
        path = tmp_path / "utf16.txt"
        path.write_text("café", encoding="utf-16")
        docs = TextLoader(path, encoding="utf-16").load()
        assert docs[0].page_content == "café"

    def test_accepts_string_path(self, text_file):
        docs = TextLoader(str(text_file)).load()
        assert len(docs) == 1
