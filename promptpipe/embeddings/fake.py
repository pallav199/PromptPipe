import hashlib
import math

from promptpipe.embeddings.base import BaseEmbeddings


class FakeEmbeddings(BaseEmbeddings):
    """Deterministic, hash-based embeddings for tests and demos.

    Each word is hashed to a bucket and signed, summed into a fixed-size
    vector, then L2-normalized. The result costs nothing, needs no network,
    and still behaves like real embeddings where it matters: identical texts
    embed identically, texts sharing vocabulary land closer together than
    disjoint ones. This makes retrieval actually work in fake-backed examples.
    """

    def __init__(self, dim: int = 64):
        """Initialize with the dimensionality of the embedding space."""
        if dim < 1:
            raise ValueError("dim must be at least 1")
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1 if digest[4] % 2 == 0 else -1
            vector[index] += sign

        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 0:
            vector = [v / norm for v in vector]
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed documents deterministically."""
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a query identically to how the same document text would be."""
        return self._embed(text)
