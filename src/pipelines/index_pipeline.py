from dataclasses import asdict
from itertools import islice
from time import monotonic

from transformers import AutoTokenizer

from src.config import ChunkSpec, Settings
from src.core.serde import digest, read_json, write_json
from src.data.chunking import FixedTokenChunker
from src.data.preprocessing import load_prepared
from src.data.sqlite_store import SQLiteStore
from src.models.vllm_client import ModelClients, VLLMEmbedder
from src.retrieval.qdrant_index import QdrantIndex


def index_identity(settings: Settings, spec: ChunkSpec, clients: ModelClients) -> dict:
    prepared = load_prepared(settings)
    return {
        "schema_version": 2, "news_sha256": prepared["news_sha256"],
        "preprocessing_version": prepared["preprocessing_version"], "chunk": asdict(spec),
        "embedding": clients.identity("embedding"), "index_batch_size": settings.indexing.batch_size,
        "distance": settings.storage.distance, "exact_search": settings.storage.exact_search,
        "text_policy": "plain_decoded_token_window",
    }


def load_index_manifest(settings: Settings, spec: ChunkSpec, clients: ModelClients) -> dict:
    manifest = read_json(settings.work / "indexes" / f"{spec.label}.json")
    expected = index_identity(settings, spec, clients)
    if manifest["identity"] != expected or manifest["config_id"] != digest(expected):
        raise ValueError(f"Index {spec.label} differs from current data or model settings; rebuild in a new work_dir")
    return manifest


def build_index(settings: Settings, spec: ChunkSpec, clients: ModelClients) -> dict:
    identity = index_identity(settings, spec, clients)
    config_id = digest(identity)
    path = settings.work / "indexes" / f"{spec.label}.json"
    if path.exists():
        return load_index_manifest(settings, spec, clients)
    model = clients.models["embedding"]
    tokenizer = AutoTokenizer.from_pretrained(model.model_id, revision=model.revision, trust_remote_code=False)
    chunker = FixedTokenChunker(tokenizer, spec, config_id)
    embedder = VLLMEmbedder(clients)
    index = QdrantIndex(settings, f"financial_news_{config_id[:24]}", embedder.dimension)
    try:
        index.create()
        with SQLiteStore(settings.metadata_path) as store:
            chunks = (chunk for document in store.documents() for chunk in chunker.split(document))
            count = 0
            last_progress = monotonic()
            while batch := list(islice(chunks, settings.indexing.batch_size)):
                vectors = embedder.encode_documents([chunk.text for chunk in batch])
                store.save_chunks(batch)
                index.upsert(batch, vectors)
                clients.drain()
                count += len(batch)
                if monotonic() - last_progress >= 10:
                    print(f"{spec.label}: indexed {count} chunks", flush=True)
                    last_progress = monotonic()
            if not count or index.count() != count or store.chunk_count(config_id) != count:
                raise ValueError("Chunk/vector counts disagree")
        manifest = {"schema_version": 2, "config_id": config_id, "collection": index.collection,
                    "identity": identity, "chunk_count": count}
        write_json(path, manifest)
        return manifest
    finally:
        index.close()
