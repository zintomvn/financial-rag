from collections.abc import Iterable, Sequence
from typing import Protocol

from src.core.entities import Answer, Candidate, Chunk, ChunkHit, Document


class Chunker(Protocol):
    def split(self, document: Document) -> Iterable[Chunk]: ...


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...

    def encode_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...

    def encode_query(self, text: str) -> Sequence[float]: ...


class Reranker(Protocol):
    def score(self, query: str, candidates: Sequence[Candidate]) -> Sequence[float]: ...


class Generator(Protocol):
    def generate(self, query: str, context: Sequence[Candidate]) -> Answer: ...


class VectorIndex(Protocol):
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None: ...

    def search(self, vector: Sequence[float], limit: int) -> Sequence[ChunkHit]: ...


class MetadataStore(Protocol):
    def save_documents(self, documents: Sequence[Document]) -> None: ...

    def save_chunks(self, chunks: Sequence[Chunk]) -> None: ...

    def get_chunks(self, chunk_ids: Sequence[str]) -> Sequence[Chunk]: ...
