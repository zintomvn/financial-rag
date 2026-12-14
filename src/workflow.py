"""Local workflow for remote model APIs and local Qdrant/SQLite."""

import argparse
import json
import math
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

from src.config import load_settings
from src.core.serde import read_json, write_json
from src.data.preprocessing import load_prepared, prepare
from src.data.sqlite_store import SQLiteStore
from src.experiments.replay import replay
from src.experiments.runner import measure
from src.models.vllm_client import ModelClients, VLLMEmbedder
from src.pipelines.index_pipeline import build_index, load_index_manifest
from src.retrieval.qdrant_index import QdrantIndex


def configure(base: str, output: str, endpoints: list[str]) -> dict:
    base_path, output_path = Path(base).resolve(), Path(output).resolve()
    if output_path == base_path or output_path.parent != base_path.parent:
        raise ValueError("Write a separate local config beside the base config to preserve repository paths")
    data = read_json(base_path)
    urls = data["deployments"]["local"]["model_urls"]
    supplied = {}
    for endpoint in endpoints:
        key, separator, url = endpoint.partition("=")
        parsed = urlparse(url)
        local_http = parsed.scheme == 'http' and parsed.hostname in ('127.0.0.1', 'localhost', '::1')
        if not separator or key not in urls or not (parsed.scheme == "https" or local_http) or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ("", "/"):
            raise ValueError("Use an HTTPS origin or loopback HTTP origin without credentials, path or query")
        supplied[key] = url.rstrip("/")
    if "embedding" not in supplied:
        raise ValueError("Supply an embedding endpoint")
    urls.update(supplied)
    write_json(output_path, data)
    load_settings(output_path)
    return {"config": str(output_path), "model_urls": urls}


def preflight(settings, variant_ids: list[str]) -> dict:
    keys = ["embedding"] + [settings.variants[key].reranker for key in variant_ids if settings.variants[key].reranker]
    with ModelClients(settings, keys) as clients:
        embedder = VLLMEmbedder(clients)
        embedder.encode_documents(["Financial news about company earnings."])
        embedder.encode_query("What happened to company earnings?")
        for key in dict.fromkeys(keys[1:]):
            body = clients.request(key, "/v1/rerank", {
                "model": clients.models[key].model_id, "query": "company earnings",
                "documents": ["The company reported higher earnings."],
                "top_n": 1, "truncate_prompt_tokens": None,
            })
            results = body.get("results", [])
            if len(results) != 1 or results[0].get("index") != 0 or not isinstance(results[0].get("relevance_score"), (int, float)) or not math.isfinite(results[0]["relevance_score"]):
                raise ValueError(f"Invalid rerank response from {key}")
        with QdrantIndex(settings, "preflight", clients.dimension) as index:
            index.client.get_collections()
        return {"preflight": "passed", "embedding_dimension": clients.dimension, "model_keys": keys}


def check(settings, grid: str = "main") -> dict:
    prepared = load_prepared(settings)
    indexes = []
    with ModelClients(settings, ["embedding"]) as clients, SQLiteStore(settings.metadata_path) as store:
        for chunk in settings.chunks(grid):
            manifest = load_index_manifest(settings, chunk, clients)
            with QdrantIndex(settings, manifest["collection"], clients.dimension) as index:
                vector = index.client.get_collection(index.collection).config.params.vectors
                if vector.size != clients.dimension or vector.distance != index.distance:
                    raise ValueError("Qdrant vector configuration differs from model settings")
                if index.count() != manifest["chunk_count"] or store.chunk_count(manifest["config_id"]) != manifest["chunk_count"]:
                    raise ValueError("Qdrant, SQLite and manifest chunk counts disagree")
                hits = index.search(VLLMEmbedder(clients).encode_query("company earnings"), 1)
                if not hits:
                    raise ValueError("Index smoke query returned no chunks")
                chunks = store.get_chunks([hit.chunk_id for hit in hits])
                if any(hit.doc_id != item.doc_id or item.config_id != manifest["config_id"] for hit, item in zip(hits, chunks, strict=True)):
                    raise ValueError("Qdrant payload differs from SQLite metadata")
            indexes.append(manifest)
    return {"check": "passed", "metadata": str(settings.metadata_path), "counts": prepared["counts"], "indexes": indexes}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    config = commands.add_parser("configure")
    config.add_argument("--base", default="configs/experiment_v1.json")
    config.add_argument("--output", default="configs/experiment.local.json")
    config.add_argument("--endpoint", action="append", required=True)
    offline = commands.add_parser("replay")
    offline.add_argument("results", type=Path)
    for name in ("preflight", "setup", "check", "measure"):
        command = commands.add_parser(name)
        command.add_argument("--config", default="configs/experiment.local.json")
        command.add_argument("--chunk-grid", choices=("main", "full"), default="main")
        command.add_argument("--variants", nargs="+", choices=("E0", "E1", "E2"), default=["E0", "E1"] if name == "measure" else ["E0"])
        if name == "measure":
            command.add_argument("--samples", type=int, default=200)
            command.add_argument("--resume", type=Path)
            command.add_argument("--stop-file", type=Path)
            command.add_argument("--session-file", type=Path)
            command.add_argument("--host-note", default="remote GPU host; retain runtime bundle")
            command.add_argument("--split", choices=("dev", "test"), default="test")
    args = parser.parse_args()
    if args.command == "configure":
        result = configure(args.base, args.output, args.endpoint)
    elif args.command == "replay":
        result = replay(args.results)
    else:
        settings = load_settings(args.config)
        load_dotenv(settings.root / ".env")
        if args.command == "preflight":
            result = preflight(settings, args.variants)
        elif args.command == "setup":
            preflight(settings, args.variants)
            if settings.metadata_path.exists():
                load_prepared(settings)
            else:
                prepare(settings)
            with ModelClients(settings, ["embedding"]) as clients:
                for chunk in settings.chunks(args.chunk_grid):
                    build_index(settings, chunk, clients)
            result = check(settings, args.chunk_grid)
        elif args.command == "check":
            result = check(settings, args.chunk_grid)
        else:
            preflight(settings, args.variants)
            check(settings, args.chunk_grid)
            result = measure(settings, args.chunk_grid, args.split, args.variants,
                             samples=args.samples, resume=args.resume, stop_file=args.stop_file,
                             session_file=args.session_file, host_note=args.host_note)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
