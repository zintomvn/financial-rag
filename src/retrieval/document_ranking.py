from collections.abc import Sequence

from src.core.entities import Candidate, Chunk, ChunkHit


def best_hits(hits: Sequence[ChunkHit], limit: int) -> list[ChunkHit]:
    documents = {}
    for hit in sorted(hits, key=lambda h: (-h.score, h.doc_id, h.chunk_id)):
        documents.setdefault(hit.doc_id, hit)
    return list(documents.values())[:limit]


def make_candidates(hits: Sequence[ChunkHit], chunks: Sequence[Chunk]) -> tuple[Candidate, ...]:
    return tuple(Candidate(h.doc_id, c, h.score, rank) for rank, (h, c) in enumerate(zip(hits, chunks, strict=True), start=1))


def ranked_ids(candidates: Sequence[Candidate], scores: Sequence[float] | None, limit: int) -> tuple[str, ...]:
    return order_documents([c.doc_id for c in candidates], scores, limit)


def order_documents(doc_ids: Sequence[str], scores: Sequence[float] | None, limit: int) -> tuple[str, ...]:
    if scores is None:
        return tuple(doc_ids[:limit])
    ordered = sorted(enumerate(zip(doc_ids, scores, strict=True)), key=lambda row: (-row[1][1], row[0], row[1][0]))
    return tuple(doc_id for _, (doc_id, _) in ordered[:limit])
