import importlib.metadata
import platform
import random
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.bootstrap import retrieval_pipeline
from src.config import ChunkSpec, Settings, Variant
from src.core.entities import Query
from src.core.serde import digest, file_hash, read_json, write_json
from src.data.sqlite_store import SQLiteStore
from src.data.preprocessing import load_prepared
from src.evaluation.metrics import document_metrics
from src.evaluation.summarize import summarize_run, summarize_runs
from src.experiments.artifacts import RunWriter, new_session, write_summary
from src.models.vllm_client import ModelClients
from src.pipelines.index_pipeline import load_index_manifest
from src.retrieval.qdrant_index import QdrantIndex


@dataclass(frozen=True)
class RunSpec:
    run_id: int
    seed: int
    chunk_config: str
    variants: tuple[str, ...]
    query_ids: tuple[str, ...]


class ExperimentRunner:
    def __init__(self, settings: Settings, clients: ModelClients, store: SQLiteStore,
                 session: Path, queries: list[Query], variants: list[Variant]):
        self.settings, self.clients, self.store = settings, clients, store
        self.session, self.queries, self.variants = session, queries, variants
        self.gold = store.gold()

    def measure_config(self, chunk: ChunkSpec) -> dict:
        manifest = load_index_manifest(self.settings, chunk, self.clients)
        write_json(self.session / "indexes" / f"{chunk.label}.json", manifest)
        with QdrantIndex(self.settings, manifest["collection"], self.clients.dimension) as index:
            if index.count() != manifest["chunk_count"]:
                raise ValueError("Index count changed since indexing")
            pipelines = {
                variant.variant_id: retrieval_pipeline(self.settings, self.clients, index, self.store, variant)
                for variant in self.variants
            }
            summaries = []
            for run_id, seed in enumerate(self.settings.run_seeds):
                self.warmup(pipelines)
                spec = RunSpec(run_id, seed, chunk.label, tuple(pipelines), tuple(q.query_id for q in self.queries))
                summaries.append(self.measure_run(spec, pipelines, manifest["config_id"]))
                print(f"{chunk.label}: run {run_id + 1}/{self.settings.measurement.runs} complete", flush=True)
        return summarize_runs(summaries)

    def warmup(self, pipelines: dict) -> None:
        queries = self.store.queries("dev")
        for pipeline in pipelines.values():
            for index in range(self.settings.measurement.warmup_queries):
                pipeline.retrieve(queries[index % len(queries)])
                self.clients.drain()

    def measure_run(self, spec: RunSpec, pipelines: dict, config_id: str) -> dict:
        order = list(self.queries)
        random.Random(spec.seed).shuffle(order)
        path = self.session / "runs" / spec.chunk_config / f"run-{spec.run_id:02d}"
        records = []
        with RunWriter(path, asdict(spec)) as writer:
            for order_index, query in enumerate(order):
                shift = (order_index + spec.run_id) % len(self.variants)
                variants = self.variants[shift:] + self.variants[:shift]
                expected_candidates = None
                for variant in variants:
                    pipeline = pipelines[variant.variant_id]
                    result = pipeline.retrieve(query)
                    fingerprint = digest([(candidate.doc_id, candidate.best_chunk.chunk_id, candidate.dense_rank)
                                          for candidate in result.candidates])
                    if expected_candidates is not None and fingerprint != expected_candidates:
                        raise ValueError(f"Candidate pool changed for query {query.query_id}")
                    expected_candidates = fingerprint
                    candidate_ids = [candidate.doc_id for candidate in result.candidates]
                    metrics = document_metrics(result.ranked_doc_ids, self.gold[query.query_id], candidate_ids,
                                               self.settings.measurement.recall_k, self.settings.measurement.mrr_k)
                    trace = {
                        "schema_version": 2, "run_id": spec.run_id, "chunk_config": spec.chunk_config,
                        "config_id": config_id, "query_id": query.query_id, "query_text": query.text,
                        "variant": variant.variant_id, "order_index": order_index, "mode": "online",
                        "session_id": self.session.name, "candidate_fingerprint": fingerprint,
                        "dense_hits": [asdict(hit) for hit in pipeline.last_hits],
                        "candidates": [{"doc_id": candidate.doc_id, "chunk_id": candidate.best_chunk.chunk_id,
                                        "dense_score": candidate.dense_score, "dense_rank": candidate.dense_rank}
                                       for candidate in result.candidates],
                        "rerank_scores": result.rerank_scores, "ranking": result.ranked_doc_ids,
                        "timing": asdict(result.timing), "metrics": metrics,
                    }
                    writer.append(trace, self.clients.drain())
                    records.append(trace)
            if len(records) != len(self.queries) * len(self.variants):
                raise ValueError("Incomplete run")
            summary = summarize_run(records)
            writer.finish(summary)
        return summary


def measure(settings: Settings, grid: str, split: str, variant_ids: list[str]) -> dict:
    if len(variant_ids) < 2 or variant_ids[0] != "E0" or len(set(variant_ids)) != len(variant_ids):
        raise ValueError("Select E0 followed by one or more distinct treatments")
    variants = [settings.variants[key] for key in variant_ids]
    prepared = load_prepared(settings)
    model_keys = ["embedding"] + [variant.reranker for variant in variants if variant.reranker]
    session = new_session(settings.path(settings.measurement.results_root), settings.experiment_id)
    with ModelClients(settings, model_keys) as clients, SQLiteStore(settings.metadata_path) as store:
        queries = store.queries(split)
        if not queries or not store.queries("dev"):
            raise ValueError("Prepared dev and requested split must both contain queries")
        gold = store.gold()
        write_json(session / "qrels.json", {query.query_id: sorted(gold[query.query_id]) for query in queries})
        write_json(session / "prepared.json", prepared)
        write_json(session / "audit.json", read_json(settings.work / "audit.json"))
        snapshot = settings.snapshot()
        manifest = {
            "schema_version": 2, "session_id": session.name, "config": snapshot, "config_sha256": digest(snapshot),
            "inference": clients.snapshot(), "split": split, "variants": variant_ids,
            "run_seeds": settings.run_seeds, "runs": settings.measurement.runs,
            "chunks": [chunk.label for chunk in settings.chunks(grid)],
            "query_ids": [query.query_id for query in queries],
            "qrels_sha256": file_hash(session / "qrels.json"), "prepared_sha256": file_hash(session / "prepared.json"),
            "client": {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(),
                       "packages": {name: importlib.metadata.version(name) for name in ("httpx", "qdrant-client", "transformers", "groq")}},
            "source_sha256": {path.relative_to(settings.root).as_posix(): file_hash(path)
                              for path in sorted((settings.root / "src").rglob("*.py"))},
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "status": "running",
            "latency_scope": "client_wall_clock_no_query_cache_no_retries_concurrency_1",
        }
        write_json(session / "manifest.json", manifest)
        (session / "environment.lock.txt").write_text(
            subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
        try:
            runner = ExperimentRunner(settings, clients, store, session, queries, variants)
            summary = {chunk.label: runner.measure_config(chunk) for chunk in settings.chunks(grid)}
            write_summary(session, summary)
            manifest.update(status="complete", summary_sha256=file_hash(session / "summary.json"))
        except BaseException:
            manifest["status"] = "failed"
            raise
        finally:
            write_json(session / "manifest.json", manifest)
    return {"results": str(session), "summary": summary}
