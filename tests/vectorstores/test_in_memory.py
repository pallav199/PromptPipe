import pytest

from promptpipe.core.documents import Document
from promptpipe.embeddings.fake import FakeEmbeddings
from promptpipe.vectorstores.in_memory import InMemoryVectorStore


@pytest.fixture
def store():
    vs = InMemoryVectorStore(FakeEmbeddings())
    vs.add_texts(
        [
            "The capital of France is Paris.",
            "Apples and bananas are fruits.",
            "The Eiffel Tower is in Paris.",
            "Quantum physics describes tiny particles.",
        ],
        metadatas=[
            {"topic": "geo"},
            {"topic": "food"},
            {"topic": "geo"},
            {"topic": "science"},
        ],
    )
    return vs


class TestAdd:
    def test_returns_unique_ids_per_text(self, store):
        ids = store.add_texts(["one", "two"])
        assert len(ids) == 2
        assert len(set(ids)) == 2

    def test_mismatched_metadata_length_raises(self):
        vs = InMemoryVectorStore(FakeEmbeddings())
        with pytest.raises(ValueError):
            vs.add_texts(["a"], metadatas=[{}, {}])

    def test_add_documents_preserves_metadata(self):
        vs = InMemoryVectorStore(FakeEmbeddings())
        docs = [Document(page_content="hello world", metadata={"src": "a.txt"})]
        vs.add_documents(docs)
        results = vs.similarity_search("hello world")
        assert results[0].metadata == {"src": "a.txt"}


class TestSimilaritySearch:
    def test_most_relevant_document_ranks_first(self, store):
        results = store.similarity_search("What is the capital of France?", k=1)
        assert results[0].page_content == "The capital of France is Paris."

    def test_k_limits_results(self, store):
        assert len(store.similarity_search("Paris", k=2)) == 2

    def test_k_larger_than_store_returns_all(self, store):
        assert len(store.similarity_search("Paris", k=100)) == 4

    def test_scores_are_sorted_descending(self, store):
        scored = store.similarity_search_with_score("Paris", k=4)
        scores = [score for _, score in scored]
        assert scores == sorted(scores, reverse=True)

    def test_exact_text_scores_one(self, store):
        scored = store.similarity_search_with_score(
            "The capital of France is Paris.", k=1
        )
        assert scored[0][1] == pytest.approx(1.0)

    def test_metadata_filter_restricts_candidates(self, store):
        results = store.similarity_search("Paris", k=10, filter={"topic": "food"})
        assert all(r.metadata["topic"] == "food" for r in results)

    def test_filter_matching_nothing_returns_empty(self, store):
        assert store.similarity_search("Paris", filter={"topic": "nope"}) == []

    def test_empty_store_returns_empty(self):
        vs = InMemoryVectorStore(FakeEmbeddings())
        assert vs.similarity_search("anything") == []


class TestRetrievalQuality:
    def test_related_query_beats_unrelated_query_for_target_doc(self, store):
        geo_hits = [
            d.page_content for d in store.similarity_search("capital of France")
        ]
        science_hits = [
            d.page_content for d in store.similarity_search("quantum particles")
        ]
        assert geo_hits[0] == "The capital of France is Paris."
        assert science_hits[0] == "Quantum physics describes tiny particles."


class TestPersistence:
    def test_save_then_load_roundtrips_search_results(self, store, tmp_path):
        from promptpipe.vectorstores.in_memory import InMemoryVectorStore

        path = tmp_path / "store.json"
        store.save(path)

        restored = InMemoryVectorStore.load(path, store.embeddings)

        original = store.similarity_search_with_score("Paris", k=4)
        reloaded = restored.similarity_search_with_score("Paris", k=4)
        assert [(d.page_content, s) for d, s in original] == pytest.approx(
            [(d.page_content, s) for d, s in reloaded]
        )

    def test_loaded_store_preserves_metadata_filtering(self, store, tmp_path):
        from promptpipe.vectorstores.in_memory import InMemoryVectorStore

        path = tmp_path / "store.json"
        store.save(path)
        restored = InMemoryVectorStore.load(path, store.embeddings)

        results = restored.similarity_search("Paris", k=10, filter={"topic": "food"})

        assert all(r.metadata["topic"] == "food" for r in results)


class TestBaseVectorStoreContract:
    def test_custom_store_implements_the_abc_and_drives_the_retriever(self):
        """Third-party stores plug into VectorStoreRetriever without touching
        InMemoryVectorStore."""
        from promptpipe.retrievers.vectorstore_retriever import VectorStoreRetriever
        from promptpipe.vectorstores.base import BaseVectorStore

        class ToyStore(BaseVectorStore):
            def __init__(self):
                self.texts: list[str] = []

            def add_texts(self, texts, metadatas=None):
                self.texts.extend(texts)
                return [f"id-{i}" for i in range(len(texts))]

            def similarity_search_with_score(self, query, k=4, filter=None):
                scored = [
                    (type("Doc", (), {"page_content": t, "metadata": {}})(), 0.5)
                    for t in reversed(self.texts[:k])
                ]
                return scored

        toy = ToyStore()
        assert isinstance(toy, BaseVectorStore)

        toy.add_texts(["a", "b", "c"])
        retriever = VectorStoreRetriever(toy, k=2)

        assert [d.page_content for d in retriever.invoke("query")] == ["b", "a"]
