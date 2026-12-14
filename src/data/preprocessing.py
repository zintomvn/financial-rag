import json
import random
import re
from collections import Counter, defaultdict
from datetime import date
from uuid import uuid4

from src.config import Settings
from src.core.entities import Document, Qrel, Query
from src.core.serde import file_hash, read_json, write_json
from src.data.sqlite_store import SQLiteStore


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def preprocess(news: list, qa: list, seed: int, dev_fraction: float):
    documents, queries, qrels = [], [], []
    audit = Counter()
    details = []
    known = set()
    for row in news:
        try:
            identifier = row["uuid"]
            if not isinstance(identifier, str) or not identifier.startswith("News-") or identifier in known:
                raise ValueError("Invalid or duplicate document ID")
            known.add(identifier)
            if not isinstance(row["Text"], str) or not clean_text(row["Text"]):
                raise ValueError("Empty or non-string document text")
            date.fromisoformat(row["Date"])
            if any(not isinstance(row[k], list) or any(not isinstance(v, str) for v in row[k]) for k in ["Company", "Symbol"]):
                raise ValueError("Company and Symbol must be string lists")
            documents.append(Document(identifier, clean_text(row["Text"]), row["Date"], tuple(row["Company"]), tuple(row["Symbol"])))
        except (KeyError, ValueError, TypeError) as exc:
            details.append({"kind": "document", "id": row.get("uuid") if isinstance(row, dict) else None, "reason": str(exc)})
            audit["invalid_documents"] += 1
    if audit["invalid_documents"]:
        raise ValueError(f"Invalid corpus rows: {json.dumps(details[:20])}")
    ids = {d.doc_id for d in documents}
    query_ids = set()
    for row in qa:
        try:
            identifier = row["uuid"]
            if not isinstance(identifier, str) or identifier in query_ids:
                raise ValueError("Invalid or duplicate query ID")
            query_ids.add(identifier)
            if not isinstance(row["question"], str) or not clean_text(row["question"]):
                raise ValueError("Empty or non-string query")
            answers = row["answers"]
            if not isinstance(answers, list):
                raise ValueError("answers must be a list")
            sources = set()
            for answer in answers:
                source = answer["source"]
                if not isinstance(source, list) or any(not isinstance(s, str) for s in source):
                    raise ValueError("Each source must be a string list")
                sources.update(source)
            if not sources:
                audit["empty_gold"] += 1
                details.append({"kind": "query", "id": identifier, "reason": "empty_gold"})
                continue
            if not all(s.startswith("News-") for s in sources):
                audit["mixed_or_non_news"] += 1
                continue
            if not sources <= ids:
                audit["unresolved_sources"] += 1
                details.append({"kind": "query", "id": identifier, "reason": "unresolved_sources", "missing": sorted(sources - ids)})
                continue
            task_type = row["type"]
            if not isinstance(task_type, str):
                raise ValueError("type must be a string")
            queries.append(Query(identifier, clean_text(row["question"]), task_type))
            qrels.extend(Qrel(identifier, s) for s in sorted(sources))
        except (KeyError, ValueError, TypeError) as exc:
            audit["invalid_queries"] += 1
            details.append({"kind": "query", "id": row.get("uuid") if isinstance(row, dict) else None, "reason": str(exc)})
    if audit["invalid_queries"]:
        raise ValueError(f"Malformed query rows: {json.dumps(details[:20])}")
    groups = defaultdict(list)
    for query in queries:
        groups[clean_text(query.text).casefold()].append(query.query_id)
    group_keys = sorted(groups)
    random.Random(seed).shuffle(group_keys)
    if len(group_keys) < 2:
        raise ValueError("Need at least two distinct query text groups for dev/test")
    dev_count = max(1, min(len(group_keys) - 1, round(len(group_keys) * dev_fraction)))
    dev_ids = {qid for key in group_keys[:dev_count] for qid in groups[key]}
    splits = {q.query_id: "dev" if q.query_id in dev_ids else "test" for q in queries}
    audit.update({"documents": len(documents), "queries_total": len(qa), "eligible_queries": len(queries), "qrels": len(qrels)})
    return documents, queries, qrels, splits, {"counts": dict(audit), "excluded": details}


def prepare(settings: Settings) -> dict:
    if settings.metadata_path.exists():
        raise FileExistsError("Prepared metadata already exists; choose a new storage.work_dir for a new snapshot")
    news_path = settings.path(settings.dataset.news_path)
    qa_path = settings.path(settings.dataset.qa_path)
    split = {"seed": settings.seed, "dev_fraction": settings.dataset.dev_fraction, "group_by": "normalized_query_text"}
    result = preprocess(read_json(news_path), read_json(qa_path), settings.seed, settings.dataset.dev_fraction)
    docs, queries, qrels, splits, audit = result
    settings.work.mkdir(parents=True, exist_ok=True)
    temporary_database = settings.work / f"prepared-{uuid4().hex}.sqlite"
    try:
        with SQLiteStore(temporary_database) as store:
            store.initialize()
            store.save_prepared(docs, queries, qrels, splits)
        temporary_database.replace(settings.metadata_path)
    finally:
        temporary_database.unlink(missing_ok=True)
    manifest = {"schema_version": 1, "news_sha256": file_hash(news_path), "qa_sha256": file_hash(qa_path),
                "preprocessing_version": 1, "split": split, "split_ids": {s: sorted(k for k, v in splits.items() if v == s) for s in ["dev", "test"]},
                "counts": audit["counts"]}
    write_json(settings.work / "prepared.json", manifest)
    write_json(settings.work / "audit.json", audit)
    return manifest


def load_prepared(settings: Settings) -> dict:
    manifest = read_json(settings.work / "prepared.json")
    expected = {"seed": settings.seed, "dev_fraction": settings.dataset.dev_fraction, "group_by": "normalized_query_text"}
    if manifest["split"] != expected:
        raise ValueError("Prepared split differs from the configured seed or fraction; prepare a new work_dir")
    for key, source in (("news_sha256", settings.dataset.news_path), ("qa_sha256", settings.dataset.qa_path)):
        if manifest[key] != file_hash(settings.path(source)):
            raise ValueError("Dataset changed since preparation; choose a new storage.work_dir")
    if not settings.metadata_path.exists():
        raise ValueError("Prepared metadata database is missing")
    with SQLiteStore(settings.metadata_path) as store:
        connection = store.connection
        if connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)] or connection.execute("PRAGMA foreign_key_check").fetchall():
            raise ValueError("Prepared SQLite integrity check failed")
        for table, key in (("documents", "documents"), ("queries", "eligible_queries"), ("qrels", "qrels")):
            if connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0] != manifest["counts"][key]:
                raise ValueError(f"Prepared {table} count differs from manifest")
        for split, identifiers in manifest["split_ids"].items():
            if sorted(query.query_id for query in store.queries(split)) != identifiers:
                raise ValueError("Prepared query split differs from manifest")
    return manifest
