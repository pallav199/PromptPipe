import math

import pytest

from promptpipe.embeddings.base import BaseEmbeddings
from promptpipe.embeddings.fake import FakeEmbeddings


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class TestFakeEmbeddings:
    def test_is_a_base_embeddings(self):
        assert isinstance(FakeEmbeddings(), BaseEmbeddings)

    def test_deterministic_across_calls(self):
        emb = FakeEmbeddings()
        assert emb.embed_query("hello world") == emb.embed_query("hello world")

    def test_respects_dimension(self):
        vectors = FakeEmbeddings(dim=32).embed_documents(["a", "b"])
        assert len(vectors) == 2
        assert all(len(v) == 32 for v in vectors)

    def test_vectors_are_unit_length(self):
        vector = FakeEmbeddings().embed_query("some words here")
        assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0)

    def test_identical_texts_have_similarity_one(self):
        emb = FakeEmbeddings()
        assert cosine(
            emb.embed_query("red apples"), emb.embed_query("red apples")
        ) == pytest.approx(1.0)

    def test_shared_words_rank_above_disjoint_words(self):
        emb = FakeEmbeddings()
        shared = cosine(
            emb.embed_query("the capital of France"),
            emb.embed_query("Paris is the capital of France"),
        )
        disjoint = cosine(
            emb.embed_query("the capital of France"),
            emb.embed_query("quantum chromodynamics describes gluons"),
        )
        assert shared > disjoint

    def test_different_texts_embed_differently(self):
        emb = FakeEmbeddings()
        assert emb.embed_query("apples") != emb.embed_query("bananas")

    def test_empty_text_gives_zero_vector(self):
        assert FakeEmbeddings().embed_query("") == [0.0] * 64

    def test_invoke_matches_embed_documents(self):
        emb = FakeEmbeddings()
        assert emb.invoke(["a b", "c"]) == emb.embed_documents(["a b", "c"])

    def test_invalid_dim_rejected(self):
        with pytest.raises(ValueError):
            FakeEmbeddings(dim=0)
