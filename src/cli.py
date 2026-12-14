import argparse
import json
from dataclasses import asdict

from dotenv import load_dotenv

from src.bootstrap import retrieval_pipeline
from src.config import load_settings
from src.core.entities import Query
from src.data.preprocessing import prepare
from src.data.sqlite_store import SQLiteStore
from src.experiments.runner import measure
from src.models.groq_generator import GroqGenerator
from src.models.vllm_client import ModelClients
from src.pipelines.index_pipeline import build_index, load_index_manifest
from src.retrieval.qdrant_index import QdrantIndex


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Financial news retrieval experiments")
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("prepare", "index", "measure", "ask"):
        command = commands.add_parser(name)
        command.add_argument("--config", default="configs/experiment_v1.json")
        command.add_argument("--environment", choices=("local", "docker"), default="local")
        if name in ("index", "measure"):
            command.add_argument("--chunk-grid", choices=("main", "full"), default="main")
        if name == "measure":
            command.add_argument("--split", choices=("dev", "test"), default="test")
            command.add_argument("--variants", nargs="+", choices=("E0", "E1", "E2"))
            command.add_argument("--samples", type=int, default=200)
        if name == "ask":
            command.add_argument("--variant")
            command.add_argument("--question", required=True)
    return root


def main() -> None:
    args = parser().parse_args()
    settings = load_settings(args.config, args.environment)
    load_dotenv(settings.root / ".env")
    if args.command == "prepare":
        result = prepare(settings)
    elif args.command == "measure":
        variant_ids = args.variants or list(settings.measurement.default_variants)
        result = measure(settings, args.chunk_grid, args.split, variant_ids, samples=args.samples)
    elif args.command == "index":
        with ModelClients(settings, ["embedding"]) as clients:
            result = [build_index(settings, chunk, clients) for chunk in settings.chunks(args.chunk_grid)]
    else:
        if not args.question.strip():
            raise ValueError("The question must not be blank")
        variant = settings.variants[args.variant or settings.measurement.default_variants[-1]]
        keys = ["embedding"] + ([variant.reranker] if variant.reranker else [])
        generator = GroqGenerator(settings)
        with ModelClients(settings, keys) as clients, SQLiteStore(settings.metadata_path) as store:
            manifest = load_index_manifest(settings, settings.chunking.main, clients)
            with QdrantIndex(settings, manifest["collection"], clients.dimension) as index:
                pipeline = retrieval_pipeline(settings, clients, index, store, variant)
                retrieval = pipeline.retrieve(Query("demo", args.question, "demo"))
                candidates = {candidate.doc_id: candidate for candidate in retrieval.candidates}
                context = [candidates[doc_id] for doc_id in retrieval.ranked_doc_ids]
                result = asdict(generator.generate(args.question, context))
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
