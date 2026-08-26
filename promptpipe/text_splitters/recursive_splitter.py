from promptpipe.text_splitters.base import BaseTextSplitter


class RecursiveCharacterTextSplitter(BaseTextSplitter):
    """Splits text recursively along natural boundaries until chunks fit.

    It tries the coarsest separator first (paragraphs), then lines, then
    sentences, then words, and only hard-slices as a last resort — so chunks
    land on semantic boundaries whenever possible instead of mid-word.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int | None = None,
        separators: list[str] | None = None,
    ):
        """Initialize the splitter.

        Args:
            chunk_size: Maximum characters per chunk.
            chunk_overlap: Characters carried over between consecutive chunks,
                so context is not lost at chunk boundaries. Defaults to 20% of
                chunk_size.
            separators: Boundary hierarchy to try, coarsest first. Defaults to
                paragraphs, newlines, sentence ends, spaces, then characters.

        Raises:
            ValueError: If sizes are nonsensical (overlap >= size, etc.).
        """
        if chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        if chunk_overlap is None:
            chunk_overlap = chunk_size // 5
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be in [0, chunk_size)"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def split_text(self, text: str) -> list[str]:
        """Split text into chunks of at most `chunk_size` characters."""
        return self._split_text(text, self.separators)

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        if not text:
            return []

        # Pick the first separator that actually appears in this text.
        separator = ""
        remaining: list[str] = []
        found = False
        for i, sep in enumerate(separators):
            if sep == "":
                break
            if sep in text:
                separator = sep
                remaining = separators[i + 1 :]
                found = True
                break

        pieces: list[str] = []
        if not found:
            # No boundary exists anywhere in this text (no paragraphs, lines,
            # sentence ends, or even spaces): hard-slice to honor the size
            # contract instead of splitting into characters.
            pieces = [
                text[start : start + self.chunk_size]
                for start in range(0, len(text), self.chunk_size)
            ]
        else:
            for piece in text.split(separator):
                if len(piece) <= self.chunk_size:
                    pieces.append(piece)
                elif remaining:
                    # Too big even for this boundary — recurse with finer ones.
                    pieces.extend(self._split_text(piece, remaining))
                else:
                    # No boundaries left: hard-slice as a last resort.
                    pieces.extend(
                        piece[start : start + self.chunk_size]
                        for start in range(0, len(piece), self.chunk_size)
                    )
        return self._merge(pieces)

    def _merge(self, pieces: list[str]) -> list[str]:
        """Greedily merge small pieces into chunks, with overlap between them."""
        chunks: list[str] = []
        current = ""
        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue
            if not current:
                current = piece
            elif len(current) + 1 + len(piece) <= self.chunk_size:
                current = f"{current} {piece}"
            else:
                chunks.append(current)
                seed = self._overlap_tail(current)
                candidate = f"{seed} {piece}" if seed else piece
                # The overlap must never push a chunk over the size contract.
                current = candidate if len(candidate) <= self.chunk_size else piece
        if current.strip():
            chunks.append(current.strip())
        return chunks

    def _overlap_tail(self, chunk: str) -> str:
        """Return the trailing overlap region of a flushed chunk, if any."""
        if self.chunk_overlap <= 0 or len(chunk) <= self.chunk_overlap:
            return ""
        return chunk[-self.chunk_overlap :].lstrip()
