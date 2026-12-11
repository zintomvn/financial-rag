import os
from collections.abc import Sequence

from qdrant_client import QdrantClient, models

from src.config import Settings
from src.core.entities import Chunk, ChunkHit


class QdrantIndex:
    def __init__(self, settings: Settings, collection: str, dimension: int):
        self.client = QdrantClient(
            url=settings.deployment.qdrant_url,
            api_key=os.environ.get(settings.storage.qdrant_api_key_env),
            timeout=settings.storage.qdrant_timeout_seconds,
        )
        self.collection, self.dimension = collection, dimension
        self.distance = models.Distance(settings.storage.distance)
        self.exact_search = settings.storage.exact_search

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def create(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(self.collection, vectors_config=models.VectorParams(size=self.dimension, distance=self.distance))

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        self.client.upsert(collection_name=self.collection, wait=True,
                           points=[models.PointStruct(id=c.chunk_id, vector=list(v), payload={"chunk_id": c.chunk_id, "doc_id": c.doc_id}) for c, v in zip(chunks, vectors, strict=True)])

    def search(self, vector: Sequence[float], limit: int) -> Sequence[ChunkHit]:
        points = self.client.query_points(collection_name=self.collection, query=list(vector), limit=limit, with_payload=True,
                                          search_params=models.SearchParams(exact=self.exact_search)).points
        return [ChunkHit(p.payload["chunk_id"], p.payload["doc_id"], p.score) for p in points]

    def count(self) -> int:
        return self.client.count(collection_name=self.collection, exact=True).count

    def close(self) -> None:
        self.client.close()
