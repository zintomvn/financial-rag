from src.config import Settings, Variant
from src.data.sqlite_store import SQLiteStore
from src.models.vllm_client import ModelClients, VLLMEmbedder, VLLMReranker
from src.pipelines.retrieval_pipeline import RetrievalPipeline
from src.retrieval.qdrant_index import QdrantIndex


def retrieval_pipeline(settings: Settings, clients: ModelClients, index: QdrantIndex, store: SQLiteStore, variant: Variant) -> RetrievalPipeline:
    retrieval = settings.retrieval
    return RetrievalPipeline(
        VLLMEmbedder(clients), index, store,
        VLLMReranker(clients, variant.reranker) if variant.reranker else None,
        retrieval.dense_top_chunks, retrieval.candidate_documents, retrieval.metric_top_documents,
    )
