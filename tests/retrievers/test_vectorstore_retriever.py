import pytest

from promptpipe.core.documents import Document
from promptpipe.core.runnable import Runnable
from promptpipe.embeddings.fake import FakeEmbeddings
from promptpipe.prompts.template import PromptTemplate
from promptpipe.retrievers.vectorstore_retriever import VectorStoreRetriever
from promptpipe.vectorstores.in_memory import InMemoryVectorStore


@pytest.fixture
def retriever():
    vs = InMemoryVectorStore(FakeEmbeddings())
    vs.add_texts(
        [
            "Paris is the capital of France.",
            "Bananas grow in bunches.",
            "The Louvre museum is in Paris.",
        ]
    )
    return VectorStoreRetriever(vs, k=2)


class TestVectorStoreRetriever:
    def test_is_runnable(self, retriever):
        assert isinstance(retriever, Runnable)

    def test_returns_k_documents(self, retriever):
        assert len(retriever.invoke("capital of France")) == 2

    def test_ranks_relevant_document_first(self, retriever):
        docs = retriever.invoke("What is the capital of France?")
        assert docs[0].page_content == "Paris is the capital of France."

    def test_default_filter_applies_to_every_query(self):
        vs = InMemoryVectorStore(FakeEmbeddings())
        vs.add_texts(
            ["geo fact about Paris", "food fact about apples"],
            metadatas=[{"topic": "geo"}, {"topic": "food"}],
        )
        retriever = VectorStoreRetriever(vs, k=5, filter={"topic": "geo"})
        docs = retriever.invoke("Paris")
        assert all(d.metadata["topic"] == "geo" for d in docs)


class TestComposition:
    def test_pipes_into_a_prompt_template_via_lambda(self, retriever):
        rag_prompt = PromptTemplate(
            "Context:\n{% for d in context %}{{ d.page_content }}\n{% endfor %}"
            "Question: {{ question }}"
        )

        def build_rag_step(docs: list[Document]) -> str:
            return rag_prompt.format(context=docs, question="What museum is in Paris?")

        chain = retriever | build_rag_step
        formatted = chain.invoke("What museum is in Paris?")
        assert "Louvre" in formatted
        assert formatted.startswith("Context:")

    def test_coerce_rejects_non_composable_values(self):
        vs = InMemoryVectorStore(FakeEmbeddings())
        retriever = VectorStoreRetriever(vs)
        with pytest.raises(TypeError):
            retriever | 42

    def test_output_documents_are_documents(self, retriever):
        docs = retriever.invoke("bananas")
        assert all(isinstance(d, Document) for d in docs)
