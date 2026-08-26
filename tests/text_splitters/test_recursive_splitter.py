import itertools

import pytest

from promptpipe.core.documents import Document
from promptpipe.text_splitters.recursive_splitter import RecursiveCharacterTextSplitter

PARAGRAPHS = (
    "Alpha paragraph about apples. Apples are red or green.\n\n"
    "Bravo paragraph about bananas. Bananas are yellow.\n\n"
    "Charlie paragraph about cherries. Cherries are dark red."
)


class TestValidation:
    def test_overlap_must_be_smaller_than_chunk_size(self):
        with pytest.raises(ValueError):
            RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=100)

    def test_negative_overlap_rejected(self):
        with pytest.raises(ValueError):
            RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=-1)

    def test_zero_chunk_size_rejected(self):
        with pytest.raises(ValueError):
            RecursiveCharacterTextSplitter(chunk_size=0)


class TestSplitText:
    def test_short_text_returns_single_chunk(self):
        splitter = RecursiveCharacterTextSplitter(chunk_size=100)
        assert splitter.split_text("short text") == ["short text"]

    def test_empty_text_returns_no_chunks(self):
        splitter = RecursiveCharacterTextSplitter()
        assert splitter.split_text("") == []

    def test_all_chunks_within_chunk_size(self):
        splitter = RecursiveCharacterTextSplitter(chunk_size=60, chunk_overlap=10)
        for chunk in splitter.split_text(PARAGRAPHS):
            assert len(chunk) <= 60

    def test_prefers_paragraph_boundaries_over_mid_word_cuts(self):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=50, chunk_overlap=5, separators=["\n\n", " ", ""]
        )
        chunks = splitter.split_text("word " * 40 + "\n\n" + "tail words here")
        # Every chunk should be built from whole words, not sliced mid-word.
        for chunk in chunks:
            assert all(w.isalnum() for w in chunk.split())

    def test_hard_slices_when_no_separator_matches(self):
        splitter = RecursiveCharacterTextSplitter(chunk_size=10, chunk_overlap=0)
        chunks = splitter.split_text("a" * 25)
        assert chunks == ["a" * 10, "a" * 10, "a" * 5]

    def test_consecutive_chunks_share_overlap(self):
        text = " ".join(f"token{i}" for i in range(30))
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=40, chunk_overlap=15, separators=[" "]
        )
        chunks = splitter.split_text(text)
        assert len(chunks) > 1
        for prev, nxt in itertools.pairwise(chunks):
            tail = prev[-15:]
            assert tail in prev
            assert nxt.startswith(tail.lstrip())

    def test_no_overlap_when_configured(self):
        text = " ".join(f"t{i}" for i in range(40))
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=20, chunk_overlap=0, separators=[" "]
        )
        chunks = splitter.split_text(text)
        for prev, nxt in itertools.pairwise(chunks):
            assert not nxt.startswith(prev[-5:])


class TestSplitDocuments:
    def test_preserves_metadata_on_every_chunk(self):
        doc = Document(page_content=PARAGRAPHS, metadata={"source": "book.txt"})
        splitter = RecursiveCharacterTextSplitter(chunk_size=80, chunk_overlap=10)
        split_docs = splitter.split_documents([doc])
        assert len(split_docs) > 1
        assert all(d.metadata == {"source": "book.txt"} for d in split_docs)

    def test_split_documents_content_matches_split_text(self):
        doc = Document(page_content=PARAGRAPHS)
        splitter = RecursiveCharacterTextSplitter(chunk_size=80, chunk_overlap=10)
        split_docs = splitter.split_documents([doc])
        assert [d.page_content for d in split_docs] == splitter.split_text(PARAGRAPHS)
