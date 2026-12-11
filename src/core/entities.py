from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    date: str
    companies: tuple[str, ...]
    symbols: tuple[str, ...]


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str
    task_type: str


@dataclass(frozen=True)
class Qrel:
    query_id: str
    doc_id: str
    relevance: int = 1


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    config_id: str
    doc_id: str
    ordinal: int
    token_start: int
    token_end: int
    text: str


@dataclass(frozen=True)
class ChunkHit:
    chunk_id: str
    doc_id: str
    score: float


@dataclass(frozen=True)
class Candidate:
    doc_id: str
    best_chunk: Chunk
    dense_score: float
    dense_rank: int


@dataclass(frozen=True)
class Timing:
    embed_ms: float
    search_ms: float
    aggregate_fetch_ms: float
    rerank_http_ms: float
    total_ms: float


@dataclass(frozen=True)
class RetrievalResult:
    query_id: str
    candidates: tuple[Candidate, ...]
    ranked_doc_ids: tuple[str, ...]
    rerank_scores: tuple[float, ...] | None
    timing: Timing


@dataclass(frozen=True)
class Answer:
    text: str
    cited_doc_ids: tuple[str, ...]
    model_id: str
    input_tokens: int
    output_tokens: int
    raw_response_json: str
