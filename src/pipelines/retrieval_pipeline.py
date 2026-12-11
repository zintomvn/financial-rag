from time import perf_counter_ns

from src.core.entities import Query, RetrievalResult, Timing
from src.core.ports import Embedder, MetadataStore, Reranker, VectorIndex
from src.retrieval.document_ranking import best_hits, make_candidates, ranked_ids


class RetrievalPipeline:
    def __init__(self, embedder: Embedder, index: VectorIndex, metadata: MetadataStore, reranker: Reranker | None,
                 dense_limit: int, candidate_limit: int, result_limit: int):
        self.embedder, self.index, self.metadata, self.reranker = embedder, index, metadata, reranker
        self.dense_limit, self.candidate_limit, self.result_limit = dense_limit, candidate_limit, result_limit
        self.last_hits = ()

    def retrieve(self, query: Query) -> RetrievalResult:
        start = perf_counter_ns()
        vector = self.embedder.encode_query(query.text)
        embedded = perf_counter_ns()
        hits = self.index.search(vector, self.dense_limit)
        searched = perf_counter_ns()
        selected = best_hits(hits, self.candidate_limit)
        chunks = self.metadata.get_chunks([h.chunk_id for h in selected])
        candidates = make_candidates(selected, chunks)
        aggregated = perf_counter_ns()
        scores = tuple(self.reranker.score(query.text, candidates)) if self.reranker is not None else None
        ids = ranked_ids(candidates, scores, self.result_limit)
        finished = perf_counter_ns()
        self.last_hits = tuple(hits)
        timing = Timing((embedded-start)/1e6, (searched-embedded)/1e6, (aggregated-searched)/1e6,
                        (finished-aggregated)/1e6 if self.reranker is not None else 0.0, (finished-start)/1e6)
        return RetrievalResult(query.query_id, candidates, ids, scores, timing)
