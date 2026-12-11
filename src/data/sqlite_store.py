import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from src.core.entities import Chunk, Document, Qrel, Query


class SQLiteStore:
    def __init__(self, path: Path):
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA foreign_keys=ON")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.connection.close()

    def initialize(self) -> None:
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS documents(doc_id TEXT PRIMARY KEY, text TEXT NOT NULL, date TEXT NOT NULL, companies TEXT NOT NULL, symbols TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS queries(query_id TEXT PRIMARY KEY, text TEXT NOT NULL, task_type TEXT NOT NULL, split TEXT NOT NULL CHECK(split IN ('dev','test')));
            CREATE TABLE IF NOT EXISTS qrels(query_id TEXT REFERENCES queries(query_id), doc_id TEXT REFERENCES documents(doc_id), relevance INTEGER NOT NULL, PRIMARY KEY(query_id,doc_id));
            CREATE TABLE IF NOT EXISTS chunks(chunk_id TEXT PRIMARY KEY, config_id TEXT NOT NULL, doc_id TEXT REFERENCES documents(doc_id), ordinal INTEGER NOT NULL, token_start INTEGER NOT NULL, token_end INTEGER NOT NULL, text TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS chunks_config ON chunks(config_id);
        """)

    def save_prepared(self, documents, queries, qrels, splits) -> None:
        with self.connection:
            self.save_documents(documents)
            self.connection.executemany("INSERT INTO queries VALUES(?,?,?,?)", [(q.query_id, q.text, q.task_type, splits[q.query_id]) for q in queries])
            self.connection.executemany("INSERT INTO qrels VALUES(?,?,?)", [(q.query_id, q.doc_id, q.relevance) for q in qrels])

    def save_documents(self, documents: Sequence[Document]) -> None:
        self.connection.executemany("INSERT INTO documents VALUES(?,?,?,?,?)", [(d.doc_id, d.text, d.date, json.dumps(d.companies), json.dumps(d.symbols)) for d in documents])

    def documents(self) -> list[Document]:
        return [Document(r[0], r[1], r[2], tuple(json.loads(r[3])), tuple(json.loads(r[4]))) for r in self.connection.execute("SELECT * FROM documents ORDER BY doc_id")]

    def queries(self, split: str) -> list[Query]:
        return [Query(*r) for r in self.connection.execute("SELECT query_id,text,task_type FROM queries WHERE split=? ORDER BY query_id", (split,))]

    def gold(self) -> dict[str, set[str]]:
        result = {}
        for query_id, doc_id in self.connection.execute("SELECT query_id,doc_id FROM qrels WHERE relevance>0"):
            result.setdefault(query_id, set()).add(doc_id)
        return result

    def save_chunks(self, chunks: Sequence[Chunk]) -> None:
        with self.connection:
            self.connection.executemany("INSERT OR REPLACE INTO chunks VALUES(?,?,?,?,?,?,?)", [(c.chunk_id, c.config_id, c.doc_id, c.ordinal, c.token_start, c.token_end, c.text) for c in chunks])

    def get_chunks(self, chunk_ids: Sequence[str]) -> Sequence[Chunk]:
        result = []
        for identifier in chunk_ids:
            row = self.connection.execute("SELECT * FROM chunks WHERE chunk_id=?", (identifier,)).fetchone()
            if row is None:
                raise ValueError(f"Missing chunk metadata {identifier}")
            result.append(Chunk(*row))
        return result

    def chunk_count(self, config_id: str) -> int:
        return self.connection.execute("SELECT count(*) FROM chunks WHERE config_id=?", (config_id,)).fetchone()[0]
