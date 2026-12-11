import math
from collections import defaultdict
from pathlib import Path

from src.core.entities import ChunkHit
from src.core.serde import digest, file_hash, read_json
from src.evaluation.metrics import document_metrics
from src.evaluation.summarize import summarize_run, summarize_runs
from src.experiments.artifacts import read_jsonl
from src.retrieval.document_ranking import best_hits, order_documents


def validate_calls(row: dict, calls: list[dict], manifest: dict) -> list[float] | None:
    baseline = row["variant"] == "E0"
    routes = ["/v1/embeddings"] if baseline else ["/v1/embeddings", "/v1/rerank"]
    if [call["route"] for call in calls] != routes:
        raise ValueError("Raw calls do not match the variant")
    models = manifest["inference"]["models"]
    embedding = models["embedding"]
    options = embedding["options"]
    query = options["query_template"].format(instruction=options["query_instruction"], query=row["query_text"])
    if calls[0]["request"] != {"model": embedding["id"], "input": [query], "normalize": True, "truncate_prompt_tokens": None}:
        raise ValueError("Raw query embedding request mismatch")
    for call in calls:
        key = call["model_key"]
        expected_key = "embedding" if call["route"] == "/v1/embeddings" else manifest["config"]["variants"][row["variant"]]["reranker"]
        if key != expected_key or call["revision"] != models[key]["revision"] or call["response"].get("model") != models[key]["id"]:
            raise ValueError("Raw inference model identity mismatch")
    if baseline:
        return None
    request = calls[-1]["request"]
    count = len(row["candidates"])
    if request.get("model") != models[calls[-1]["model_key"]]["id"] or request.get("query") != row["query_text"]:
        raise ValueError("Raw reranker request model or query mismatch")
    if not isinstance(request.get("documents"), list) or len(request["documents"]) != count or any(not isinstance(text, str) or not text for text in request["documents"]):
        raise ValueError("Raw reranker document count or content mismatch")
    if request.get("top_n") != count or request.get("truncate_prompt_tokens") is not None:
        raise ValueError("Raw reranker ranking or truncation policy mismatch")
    results = calls[-1]["response"]["results"]
    if len(results) != count or {item["index"] for item in results} != set(range(count)):
        raise ValueError("Reranker results must contain one unique index per candidate")
    scores = [item["relevance_score"] for item in sorted(results, key=lambda item: item["index"])]
    if any(not isinstance(score, (int, float)) or not math.isfinite(score) for score in scores):
        raise ValueError("Invalid raw reranker scores")
    return scores


def replay_run(path: Path, manifest: dict, gold: dict[str, set[str]], chunk: str, run_id: int) -> dict:
    status = read_json(path / "status.json")
    config, variants, query_ids = manifest["config"], manifest["variants"], manifest["query_ids"]
    if status["state"] != "complete" or status["run_id"] != run_id or status["chunk_config"] != chunk:
        raise ValueError("Incomplete or mislabeled run")
    if status["variants"] != variants or status["query_ids"] != query_ids or status["seed"] != manifest["run_seeds"][run_id]:
        raise ValueError("Run specification differs from manifest")
    if set(status["hashes"]) != {"queries.jsonl", "responses.jsonl", "summary.json"}:
        raise ValueError("Run status must contain every required artifact hash")
    for name, expected_hash in status["hashes"].items():
        if file_hash(path / name) != expected_hash:
            raise ValueError(f"Run artifact hash mismatch: {name}")
    records = read_jsonl(path / "queries.jsonl")
    responses = read_jsonl(path / "responses.jsonl")
    raw_calls = {(row["query_id"], row["variant"]): row["calls"] for row in responses}
    expected = {(query_id, variant) for query_id in query_ids for variant in variants}
    if len(records) != len(expected) or {(row["query_id"], row["variant"]) for row in records} != expected:
        raise ValueError("Run has duplicate, missing or unexpected query results")
    if len(responses) != len(expected) or set(raw_calls) != expected:
        raise ValueError("Run has duplicate, missing or unexpected raw responses")
    fingerprints = defaultdict(set)
    rebuilt = []
    for row in records:
        if row["schema_version"] != 2 or row["run_id"] != run_id or row["chunk_config"] != chunk or row["session_id"] != manifest["session_id"] or row["mode"] != "online":
            raise ValueError("Invalid trace provenance")
        selected = best_hits([ChunkHit(**hit) for hit in row["dense_hits"]], config["retrieval"]["candidate_documents"])
        candidates = [{"doc_id": hit.doc_id, "chunk_id": hit.chunk_id, "dense_score": hit.score, "dense_rank": rank}
                      for rank, hit in enumerate(selected, start=1)]
        if candidates != row["candidates"]:
            raise ValueError("Candidate aggregation differs from dense hits")
        fingerprint = digest([(candidate["doc_id"], candidate["chunk_id"], candidate["dense_rank"]) for candidate in candidates])
        if fingerprint != row["candidate_fingerprint"]:
            raise ValueError("Candidate fingerprint mismatch")
        fingerprints[row["query_id"]].add(fingerprint)
        scores = validate_calls(row, raw_calls[(row["query_id"], row["variant"])], manifest)
        if scores != row["rerank_scores"]:
            raise ValueError("Trace scores differ from raw response")
        candidate_ids = [candidate["doc_id"] for candidate in candidates]
        ranking = list(order_documents(candidate_ids, scores, config["retrieval"]["metric_top_documents"]))
        metrics = document_metrics(ranking, gold[row["query_id"]], candidate_ids,
                                   config["measurement"]["recall_k"], config["measurement"]["mrr_k"])
        if ranking != row["ranking"] or metrics != row["metrics"]:
            raise ValueError("Recomputed ranking or metrics differ from logs")
        expected_timings = {"embed_ms", "search_ms", "aggregate_fetch_ms", "rerank_http_ms", "total_ms"}
        if set(row["timing"]) != expected_timings or any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 for value in row["timing"].values()):
            raise ValueError("Invalid recorded latency")
        rebuilt.append({**row, "ranking": ranking, "metrics": metrics})
    if any(len(values) != 1 for values in fingerprints.values()):
        raise ValueError("Candidate pools differ across variants")
    summary = summarize_run(rebuilt)
    if summary != read_json(path / "summary.json"):
        raise ValueError("Recomputed run summary differs from recorded summary")
    return summary


def replay(results: Path) -> dict:
    manifest = read_json(results / "manifest.json")
    if manifest.get("schema_version") != 2 or manifest.get("status") != "complete":
        raise ValueError("Replay requires a complete schema-v2 session")
    if digest(manifest["config"]) != manifest["config_sha256"]:
        raise ValueError("Config hash mismatch")
    for name, hash_key in (("qrels.json", "qrels_sha256"), ("prepared.json", "prepared_sha256"), ("summary.json", "summary_sha256")):
        if file_hash(results / name) != manifest[hash_key]:
            raise ValueError(f"Artifact hash mismatch: {name}")
    raw_gold = read_json(results / "qrels.json")
    if not isinstance(raw_gold, dict) or not raw_gold or any(not isinstance(documents, list) or not documents or len(documents) != len(set(documents)) or any(not isinstance(doc_id, str) or not doc_id for doc_id in documents) for documents in raw_gold.values()):
        raise ValueError("Replay qrels must contain nonempty unique document ID lists")
    gold = {query_id: set(documents) for query_id, documents in raw_gold.items()}
    if set(gold) != set(manifest["query_ids"]):
        raise ValueError("Qrels query set mismatch")
    summary = {}
    for chunk in manifest["chunks"]:
        runs = [replay_run(results / "runs" / chunk / f"run-{run_id:02d}", manifest, gold, chunk, run_id)
                for run_id in range(manifest["runs"])]
        summary[chunk] = summarize_runs(runs)
    if summary != read_json(results / "summary.json"):
        raise ValueError("Recomputed session summary differs from recorded summary")
    return {"replay": "verified", "latency": "summarized_from_recorded_timings_not_remeasured", "summary": summary}
