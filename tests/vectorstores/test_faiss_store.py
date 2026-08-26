import pytest

from promptpipe.embeddings.fake import FakeEmbeddings
from promptpipe.vectorstores.faiss_store import FaissVectorStore
from promptpipe.vectorstores.in_memory import InMemoryVectorStore

faiss = pytest.importorskip("faiss", reason="faiss-cpu not installed")

TEXTS = [
    "The capital of France is Paris.",
    "Apples and bananas are fruits.",
    "The Eiffel Tower is in Paris.",
    "Quantum physics describes tiny particles.",
]
METADATAS = [
    {"topic": "geo"},
    {"topic": "food"},
    {"topic": "geo"},
    {"topic": "science"},
]


@pytest.fixture
def store():
    vs = FaissVectorStore(FakeEmbeddings())
    vs.add_texts(TEXTS, metadatas=METADATAS)
    return vs


class TestFaissVectorStore:
    def test_most_relevant_document_ranks_first(self, store):
        results = store.similarity_search("What is the capital of France?", k=1)
        assert results[0].page_content == TEXTS[0]

    def test_k_limits_results(self, store):
        assert len(store.similarity_search("Paris", k=2)) == 2

    def test_scores_sorted_descending_and_exact_match_is_one(self, store):
        scored = store.similarity_search_with_score(TEXTS[0], k=4)
        scores = [score for _, score in scored]
        assert scores == sorted(scores, reverse=True)
        assert scored[0][1] == pytest.approx(1.0)

    def test_metadata_filter(self, store):
        results = store.similarity_search("Paris", k=10, filter={"topic": "food"})
        assert all(r.metadata["topic"] == "food" for r in results)

    def test_empty_store_returns_empty(self):
        assert FaissVectorStore(FakeEmbeddings()).similarity_search("x") == []

    def test_incremental_adds_extend_the_index(self, store):
        store.add_texts(["A brand new fact about otters."])
        assert len(store.similarity_search("otters", k=10)) == 5

    def test_matches_in_memory_store_results_exactly(self):
        faiss_store = FaissVectorStore(FakeEmbeddings())
        memory_store = InMemoryVectorStore(FakeEmbeddings())
        for vs in (faiss_store, memory_store):
            vs.add_texts(TEXTS, metadatas=METADATAS)
        for query in ["capital of France", "quantum", "fruit salad"]:
            assert [d.page_content for d in faiss_store.similarity_search(query)] == [
                d.page_content for d in memory_store.similarity_search(query)
            ]

    def test_save_load_roundtrip_rebuilds_the_index(self, store, tmp_path):
        path = tmp_path / "faiss-store.json"
        store.save(path)

        # Loading through the subclass rebuilds its FAISS index via _on_restore.
        restored = FaissVectorStore.load(path, store.embeddings)
        assert isinstance(restored, FaissVectorStore)

        # The rebuilt index must answer queries identically to the original.
        original = [d.page_content for d in store.similarity_search("capital", k=2)]
        reloaded = [d.page_content for d in restored.similarity_search("capital", k=2)]
        assert reloaded == original

    def test_loaded_empty_store_stays_queryable(self, tmp_path):
        empty = FaissVectorStore(FakeEmbeddings())
        path = tmp_path / "empty.json"
        empty.save(path)

        restored = FaissVectorStore.load(path, FakeEmbeddings())

        assert restored.similarity_search("anything") == []
