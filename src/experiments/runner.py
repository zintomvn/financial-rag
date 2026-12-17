import importlib.metadata
import platform
import random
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
from src.experiments.checkpoint import EvaluationPaused, select_queries, save_pair, load_pairs, session_lock
from src.models.vllm_client import ModelClients
from src.pipelines.index_pipeline import load_index_manifest
from src.retrieval.qdrant_index import QdrantIndex


def installed_packages() -> str:
    """Like `pip freeze`, but also works in environments without pip, such as uv's."""
    packages = {f"{item.metadata['Name']}=={item.version}" for item in importlib.metadata.distributions()}
    return "\n".join(sorted(packages, key=str.lower)) + "\n"


@dataclass(frozen=True)
class RunSpec:
    run_id: int
    seed: int
    chunk_config: str
    variants: tuple[str, ...]
    query_ids: tuple[str, ...]


class ExperimentRunner:
    def __init__(self, settings: Settings, clients: ModelClients, store: SQLiteStore,
                 session: Path, queries: list[Query], variants: list[Variant], stop_file: Path | None = None):
        self.settings, self.clients, self.store = settings, clients, store
        self.session, self.queries, self.variants = session, queries, variants
        self.gold = store.gold()
        self.stop_file = stop_file

    def check_pause(self):
        if self.stop_file and self.stop_file.exists():
            raise EvaluationPaused("Stop requested; committed query pairs are safe")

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
                self.check_pause()
                completed = self.session / "runs" / chunk.label / f"run-{run_id:02d}"
                if (completed / "status.json").exists() and read_json(completed / "status.json")["state"] == "complete":
                    from src.experiments.replay import replay_run
                    session_manifest = read_json(self.session / "manifest.json")
                    summaries.append(replay_run(completed, session_manifest, self.gold, chunk.label, run_id))
                    print(f"{chunk.label}: run {run_id + 1} already complete; verified and skipped", flush=True)
                    continue
                print(f"{chunk.label}: run {run_id + 1}/{self.settings.measurement.runs} warming up", flush=True)
                self.warmup(pipelines)
                spec = RunSpec(run_id, seed, chunk.label, tuple(pipelines), tuple(q.query_id for q in self.queries))
                summaries.append(self.measure_run(spec, pipelines, manifest["config_id"]))
                print(f"{chunk.label}: run {run_id + 1}/{self.settings.measurement.runs} complete", flush=True)
        return summarize_runs(summaries)

    def warmup(self, pipelines: dict) -> None:
        queries = self.store.queries("dev")
        for variant, pipeline in pipelines.items():
            for index in range(self.settings.measurement.warmup_queries):
                self.check_pause()
                pipeline.retrieve(queries[index % len(queries)])
                self.clients.drain()
                print(f"warmup {variant}: {index + 1}/{self.settings.measurement.warmup_queries}", flush=True)

    def measure_run(self, spec: RunSpec, pipelines: dict, config_id: str) -> dict:
        order = list(self.queries)
        random.Random(spec.seed).shuffle(order)
        path = self.session / "runs" / spec.chunk_config / f"run-{spec.run_id:02d}"
        spec_data = asdict(spec)
        pairs_path = path / "checkpoints"
        pairs = load_pairs(pairs_path, spec_data, config_id, order)
        records = []
        with RunWriter(path, spec_data, resume=path.exists()) as writer:
            for rows, responses in pairs:
                for row, response in zip(rows, responses, strict=True):
                    writer.append(row, response["calls"])
                    records.append(row)
            print(f"{spec.chunk_config}: run {spec.run_id + 1}, restored {len(pairs)}/{len(order)} paired queries", flush=True)
            for order_index, query in enumerate(order):
                if order_index < len(pairs):
                    continue
                self.check_pause()
                pair_rows, pair_responses = [], []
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
                        "hosting_segment": getattr(self, "hosting_segment", 0),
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
                    pair_rows.append(trace)
                    pair_responses.append({"query_id": query.query_id, "variant": variant.variant_id, "calls": self.clients.drain()})
                save_pair(pairs_path / f"{order_index:06d}.json", spec_data, config_id, pair_rows, pair_responses)
                for row, response in zip(pair_rows, pair_responses, strict=True):
                    writer.append(row, response["calls"])
                    records.append(row)
                print(f"{spec.chunk_config}: run {spec.run_id + 1}/{self.settings.measurement.runs}, "
                      f"queries {order_index + 1}/{len(order)} complete (checkpoint saved)", flush=True)
            if len(records) != len(self.queries) * len(self.variants):
                raise ValueError("Incomplete run")
            summary = summarize_run(records)
            writer.finish(summary)
        return summary


def measure(settings: Settings, grid: str, split: str, variant_ids: list[str], *,
            samples: int | None = None, resume: Path | None = None,
            stop_file: Path | None = None, session_file: Path | None = None,
            host_note: str = "Initial remote GPU host") -> dict:
    if len(variant_ids) < 2 or variant_ids[0] != "E0" or len(set(variant_ids)) != len(variant_ids):
        raise ValueError("Select E0 followed by one or more distinct treatments")
    variants = [settings.variants[key] for key in variant_ids]
    prepared = load_prepared(settings)
    model_keys = ["embedding"] + [variant.reranker for variant in variants if variant.reranker]
    session = resume.resolve() if resume else new_session(settings.path(settings.measurement.results_root), settings.experiment_id)
    with session_lock(session), ModelClients(settings, model_keys) as clients, SQLiteStore(settings.metadata_path) as store:
        queries = select_queries(store.queries(split), samples, settings.seed)
        if not queries or not store.queries("dev"):
            raise ValueError("Prepared dev and requested split must both contain queries")
        gold = store.gold()
        gold_subset = {query.query_id: sorted(gold[query.query_id]) for query in queries}
        if not resume:
            write_json(session / "qrels.json", gold_subset)
        if not resume:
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
            "sampling": {"limit": samples, "method": "sha256_seed_query_id", "seed": settings.seed},
            "checkpoint_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "status": "running",
            "latency_scope": "client_wall_clock_no_query_cache_no_retries_concurrency_1",
        }
        if resume:
            previous = read_json(session / "manifest.json")
            if previous.get("checkpoint_version") != 1:
                raise ValueError("This session predates resumable checkpoints; start a new session")
            if digest(previous["config"]) != previous["config_sha256"]:
                raise ValueError("Saved session config hash mismatch")
            def without_endpoints(value):
                value = dict(value)
                if "deployment" in value:
                    value["deployment"] = dict(value["deployment"])
                    value["deployment"].pop("model_urls", None)
                value.pop("endpoints", None)
                return value
            for key in ("split", "variants", "run_seeds", "runs", "chunks", "query_ids", "sampling", "source_sha256", "client"):
                if digest(previous[key]) != digest(manifest[key]):
                    raise ValueError(f"Resume identity mismatch: {key}")
            for key in ("config", "inference"):
                if digest(without_endpoints(previous[key])) != digest(without_endpoints(manifest[key])):
                    raise ValueError(f"Resume identity mismatch: {key}")
            if (digest(read_json(session / "qrels.json")) != digest(gold_subset)
                    or digest(read_json(session / "prepared.json")) != digest(prepared)):
                raise ValueError("Resume dataset differs")
            for name, key in (("qrels.json", "qrels_sha256"), ("prepared.json", "prepared_sha256")):
                if file_hash(session / name) != previous[key]:
                    raise ValueError(f"Resume evidence hash mismatch: {name}")
            if previous["status"] == "complete":
                from src.experiments.replay import replay
                return {"results": str(session), **replay(session)}
            manifest = previous
        for previous_segment in manifest.get("hosting_segments", []):
            if "ended_at_utc" not in previous_segment:
                previous_segment["outcome"] = "process_terminated_without_finalization"
        manifest["status"] = "running"
        segment = {"id": len(manifest.get("hosting_segments", [])),
                   "started_at_utc": datetime.now(timezone.utc).isoformat(),
                   "host_note": host_note, "endpoints": clients.snapshot()["endpoints"],
                   "resumed": bool(resume)}
        manifest.setdefault("hosting_segments", []).append(segment)
        manifest["latency_caveat"] = "Session may span hosting restarts; inspect hosting_segments and per-query hosting_segment."
        write_json(session / "manifest.json", manifest)
        if session_file:
            write_json(session_file, {"session": str(session)})
        print(f"Evaluation session: {session}; {len(queries)} {split} queries, "
              f"variants {', '.join(variant_ids)}, {settings.measurement.runs} runs", flush=True)
        try:
            (session / (f"environment.segment-{segment['id']}.lock.txt" if resume else "environment.lock.txt")).write_text(
                installed_packages(), encoding="utf-8")
            runner = ExperimentRunner(settings, clients, store, session, queries, variants, stop_file)
            runner.hosting_segment = segment["id"]
            summary = {chunk.label: runner.measure_config(chunk) for chunk in settings.chunks(grid)}
            write_summary(session, summary)
            manifest.update(status="complete", summary_sha256=file_hash(session / "summary.json"))
        except EvaluationPaused:
            manifest["status"] = "paused"
            print("Evaluation paused safely. Resume the same session after restoring the host.", flush=True)
            return {"results": str(session), "status": "paused"}
        except BaseException:
            manifest["status"] = "interrupted"
            raise
        finally:
            segment["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
            segment["outcome"] = manifest["status"]
            write_json(session / "manifest.json", manifest)
    return {"results": str(session), "summary": summary}
